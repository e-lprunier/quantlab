import json
import math
from pathlib import Path

import pytest

from quantlab.valuation.bodacc import (
    MAX_LIMIT,
    BodaccError,
    accounts_filings,
    collective_status,
    company_notices,
    company_records,
    default_since,
    describe_filings,
    extract_price,
    fetch_records,
    parse_amount,
    parse_sale,
    price_summary,
    search_sales,
)

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "views" / "6_MA.py"
SIREN = "552032534"


def judgment_record(
    nature: str, date: str = "2026-03-10", complement: str = "", parution: str = "2026-03-12"
) -> dict:
    return {
        "publicationavis": "A",
        "familleavis": "collective",
        "familleavis_lib": "Procédures collectives",
        "dateparution": parution,
        "tribunal": "TRIBUNAL DE COMMERCE DE PARIS",
        "commercant": "DEMO SAS",
        "ville": "PARIS",
        "registre": [SIREN, "552 032 534"],
        "jugement": json.dumps(
            {
                "famille": "Jugement d'ouverture",
                "nature": nature,
                "date": date,
                "complementJugement": complement,
            },
            ensure_ascii=False,
        ),
    }


def filing_record(closing: str, confidential: bool, parution: str = "2026-06-15") -> dict:
    descriptif = "Comptes annuels et rapports."
    if confidential:
        descriptif += (
            " Les comptes annuels sont accompagnés d'une déclaration de "
            "confidentialité en application du deuxième alinéa de l'article "
            "L. 232-25 du code de commerce."
        )
    return {
        "publicationavis": "C",
        "familleavis": "comptes",
        "familleavis_lib": "Dépôt des comptes annuels",
        "dateparution": parution,
        "registre": [SIREN],
        "depot": json.dumps(
            {
                "typeDepot": "Comptes annuels et rapports",
                "dateCloture": closing,
                "descriptif": descriptif,
            },
            ensure_ascii=False,
        ),
    }


def sale_record(
    descriptif: str, name="BOULANGERIE DU PARC", city="LYON", dep="69", parution="2026-02-02"
) -> dict:
    return {
        "publicationavis": "A",
        "familleavis": "vente",
        "familleavis_lib": "Ventes et cessions",
        "dateparution": parution,
        "commercant": name,
        "ville": city,
        "numerodepartement": dep,
        "acte": json.dumps(
            {"vente": {"categorie": "Cession", "descriptif": descriptif}}, ensure_ascii=False
        ),
    }


# ----------------------------------------------------------------------------- 1. procédures


def test_collective_status_flags_open_procedure():
    st = collective_status(
        [
            judgment_record(
                "Jugement d'ouverture d'une procédure de redressement judiciaire",
                "2026-03-10",
                "Date de cessation des paiements : 1er février 2026",
            ),
        ]
    )
    assert st.alert and not st.severe
    assert st.latest.kind == "ouverture" and st.latest.tribunal.startswith("TRIBUNAL")
    assert "redressement judiciaire" in st.headline and "10/03/2026" in st.headline


def test_collective_status_uses_the_most_recent_judgment():
    st = collective_status(
        [
            judgment_record("Jugement d'ouverture d'une procédure de sauvegarde", "2024-01-15"),
            judgment_record("Jugement de clôture pour extinction du passif", "2025-11-20"),
        ]
    )
    assert st.latest.date == "2025-11-20" and st.latest.kind == "clôture"
    assert not st.alert and "clôturée" in st.headline


def test_liquidation_is_severe():
    st = collective_status(
        [judgment_record("Jugement prononçant la liquidation judiciaire", "2026-05-02")]
    )
    assert st.alert and st.severe and st.latest.kind == "liquidation"


def test_plan_is_still_an_open_situation():
    st = collective_status([judgment_record("Jugement arrêtant le plan de redressement")])
    assert st.latest.kind == "plan" and st.alert


def test_no_procedure_is_not_an_alert():
    st = collective_status([filing_record("2025-12-31", False)])
    assert st.judgments == [] and not st.alert and not st.severe
    assert "Aucune procédure" in st.headline


def test_judgment_accepts_already_decoded_json():
    rec = judgment_record("Jugement d'ouverture d'une procédure de redressement judiciaire")
    rec["jugement"] = json.loads(rec["jugement"])  # l'API peut renvoyer l'objet directement
    assert collective_status([rec]).alert


# ----------------------------------------------------------------------------- 2. comptes


def test_filings_detect_confidentiality():
    f = accounts_filings([filing_record("2025-12-31", True)])[0]
    assert f.confidential and f.year == "2025" and f.published == "2026-06-15"
    assert f.kind == "Comptes annuels et rapports"


def test_filings_sorted_and_described():
    rows = [
        filing_record("2023-12-31", True, "2024-06-10"),
        filing_record("2025-12-31", True, "2026-06-15"),
    ]
    filings = accounts_filings(rows)
    assert [f.year for f in filings] == ["2025", "2023"]
    phrase = describe_filings(filings)
    assert "2 dépôt(s)" in phrase and "2023 à 2025" in phrase
    assert "tous avec déclaration de confidentialité" in phrase and "à la main" in phrase


def test_describe_filings_public_and_empty():
    public = describe_filings(accounts_filings([filing_record("2025-12-31", False)]))
    assert "sans déclaration de confidentialité" in public and "exercice 2025" in public
    assert "Aucun dépôt" in describe_filings([])
    mixed = describe_filings(
        accounts_filings([filing_record("2025-12-31", True), filing_record("2024-12-31", False)])
    )
    assert "dont 1 avec déclaration" in mixed


# ----------------------------------------------------------------------------- 3. cessions


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Fonds de commerce, moyennant le prix de 185 000 EUR.", 185000),
        ("Cession consentie au prix de 92.000 €", 92000),
        ("Prix : 1 250 000,50 euros", 1250000.5),
        ("Oppositions dans les dix jours. 85000 €", 85000),
        ("Fonds de commerce de restauration, aucune mention", math.nan),
    ],
)
def test_extract_price(text, expected):
    got = extract_price(text)
    assert (math.isnan(got) and math.isnan(expected)) or got == pytest.approx(expected)


def test_price_prefers_the_amount_announced_as_price():
    text = "Stock évalué 12 000 € ; fonds cédé moyennant le prix de 240 000 €"
    assert extract_price(text) == 240000


def test_parse_amount_handles_french_and_thousand_separators():
    assert parse_amount("150 000,50") == 150000.5
    assert parse_amount("1.234.567") == 1234567
    assert parse_amount("12,5") == 12.5
    assert math.isnan(parse_amount("")) and math.isnan(parse_amount("abc"))


def test_parse_sale_fields():
    s = parse_sale(sale_record("Fonds de boulangerie, moyennant le prix de 185 000 EUR."))
    assert s.price == 185000 and s.name == "BOULANGERIE DU PARC" and s.city == "LYON"
    assert s.category == "Cession" and s.year == "2026" and "boulangerie" in s.description


def test_price_summary_ignores_missing_prices():
    sales = [parse_sale(sale_record(f"prix de {p} EUR")) for p in (80000, 120000, 200000)]
    sales.append(parse_sale(sale_record("sans montant")))
    stats = price_summary(sales)
    assert stats["n"] == 3 and stats["median"] == 120000
    assert stats["min"] == 80000 and stats["max"] == 200000
    assert price_summary([])["n"] == 0


def test_search_sales_builds_the_query():
    seen = {}

    def fake(url, params=None, timeout=20):
        seen.update(params)
        return {"results": [sale_record("prix de 95 000 EUR")]}

    sales = search_sales("boulangerie", "69", "2021-01-01", get_json=fake)
    w = seen["where"]
    assert 'familleavis_lib like "vente"' in w
    assert 'search(*, "boulangerie")' in w and 'numerodepartement like "69"' in w
    assert "dateparution >= date'2021-01-01'" in w
    assert len(sales) == 1 and sales[0].price == 95000
    search_sales("", get_json=fake)
    assert "search(*" not in seen["where"] and "numerodepartement" not in seen["where"]


def test_search_sales_escapes_quotes():
    seen = {}

    def fake(url, params=None, timeout=20):
        seen.update(params)
        return {"results": []}

    search_sales('bar "chez Jo"', get_json=fake)
    assert '"' not in seen["where"].split('search(*, "')[1].split('")')[0]


# ----------------------------------------------------------------------------- requêtes


def test_fetch_records_clamps_limit_and_sorts():
    seen = {}

    def fake(url, params=None, timeout=20):
        seen.update(params)
        assert url.endswith("/catalog/datasets/annonces-commerciales/records")
        return {"results": []}

    fetch_records("x", limit=500, get_json=fake)
    assert seen["limit"] == MAX_LIMIT and seen["order_by"] == "dateparution DESC"


def test_company_records_tries_each_siren_spelling():
    tried = []

    def fake(url, params=None, timeout=20):
        tried.append(params["where"])
        # seule la troisième écriture renvoie quelque chose
        return {"results": [filing_record("2025-12-31", True)]} if len(tried) == 3 else {}

    rows = company_records("552 032 534", get_json=fake)
    assert len(tried) == 3 and len(rows) == 1
    assert tried[0].endswith('"552032534"') and "search(registre" in tried[2]


def test_company_notices_splits_families():
    def fake(url, params=None, timeout=20):
        return {
            "results": [
                judgment_record("Jugement prononçant la liquidation judiciaire", "2026-05-02"),
                filing_record("2025-12-31", True),
            ]
        }

    n = company_notices(SIREN, get_json=fake)
    assert n.siren == SIREN and n.count == 2
    assert n.collective.severe and len(n.filings) == 1
    assert "confidentialité" in n.filings_sentence


def test_invalid_siren():
    with pytest.raises(BodaccError, match="9 chiffres"):
        company_records("123", get_json=lambda *a, **k: {})


@pytest.mark.parametrize(
    "code,message",
    [
        (429, "Trop de requêtes"),
        (503, "indisponible"),
        (500, "indisponible"),
        (400, "refusée"),
        (404, "refusée"),
    ],
)
def test_http_status_codes_are_translated(monkeypatch, code, message):
    """Les codes d'erreur HTTP deviennent des messages lisibles."""
    import requests

    import quantlab.valuation.bodacc as bod

    class Resp:
        status_code = code

        def json(self):
            return {}

    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    with pytest.raises(BodaccError, match=message):
        bod._http_json("https://exemple/records")


def test_successful_call_returns_payload(monkeypatch):
    import requests

    import quantlab.valuation.bodacc as bod

    class Resp:
        status_code = 200

        def json(self):
            return {"results": [{"ok": 1}]}

    captured = {}

    def fake_get(url, params=None, timeout=20, headers=None):
        captured.update(url=url, params=params, headers=headers)
        return Resp()

    monkeypatch.setattr(requests, "get", fake_get)
    assert bod._http_json("https://exemple/records", {"where": "x"})["results"] == [{"ok": 1}]
    assert captured["params"] == {"where": "x"} and captured["headers"]["Accept"]


def test_network_failure_is_wrapped():
    def boom(url, params=None, timeout=20):
        raise ConnectionError("hors ligne")

    with pytest.raises(BodaccError, match="injoignable"):
        fetch_records("x", get_json=boom)


def test_default_since():
    assert default_since(5).endswith("-01-01") and len(default_since(5)) == 10


# ----------------------------------------------------------------------------- page


def test_page_shows_collective_banner_and_filing_reason(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import quantlab.valuation.bodacc as bod
    import quantlab.valuation.inpi as inpi

    monkeypatch.setattr(
        inpi,
        "search_companies_fr",
        lambda q: [inpi.CompanyHit(SIREN, "DEMO SAS", "PARIS", "10.39B", "12", True, math.nan, "")],
    )

    def no_accounts(self, siren):
        raise inpi.INPIError("Pas de comptes chiffrés exploitables.")

    monkeypatch.setattr(inpi.INPIClient, "accounts", no_accounts)
    monkeypatch.setattr(
        bod,
        "company_notices",
        lambda siren: company_notices(
            siren,
            get_json=lambda url, params=None, timeout=20: {
                "results": [
                    judgment_record(
                        "Jugement d'ouverture d'une procédure de redressement judiciaire"
                    ),
                    filing_record("2025-12-31", True),
                ]
            },
        ),
    )

    at = AppTest.from_file(str(PAGE), default_timeout=120)
    at.secrets["inpi"] = {"username": "u", "password": "p"}
    at.run()
    source = next(r for r in at.radio if r.label == "Source des comptes")
    source.set_value(next(o for o in source.options if "INPI" in o))
    at.run()
    at.text_input[0].set_value("demo")
    next(b for b in at.button if b.label == "Rechercher").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    warnings = " ".join(w.value for w in at.warning)
    assert "Procédure collective publiée au BODACC" in warnings
    assert "redressement judiciaire" in warnings
    errors = " ".join(e.value for e in at.error)
    assert "déclaration de confidentialité" in errors


def test_page_survives_bodacc_outage(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import quantlab.valuation.bodacc as bod
    import quantlab.valuation.inpi as inpi

    monkeypatch.setattr(
        inpi,
        "search_companies_fr",
        lambda q: [inpi.CompanyHit(SIREN, "DEMO SAS", "PARIS", "", "", True, math.nan, "")],
    )

    def boom(siren):
        raise BodaccError("Le service BODACC est momentanément indisponible.")

    monkeypatch.setattr(bod, "company_notices", boom)
    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    source = next(r for r in at.radio if r.label == "Source des comptes")
    source.set_value(next(o for o in source.options if "INPI" in o))
    at.run()
    at.text_input[0].set_value("demo")
    next(b for b in at.button if b.label == "Rechercher").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("non vérifiées" in c.value for c in at.caption)
