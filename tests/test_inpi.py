import math
from pathlib import Path

import pytest

from quantlab.valuation import from_table
from quantlab.valuation.inpi import (
    INPIClient,
    INPIError,
    accounts_table,
    parse_bilan_saisi,
    search_companies_fr,
)

PAGE = Path(__file__).parents[1] / "src" / "quantlab" / "app" / "views" / "6_MA.py"


def doc_c(year: int, scale: float = 1.0, conf: str = "Public") -> dict:
    def v(x):
        return str(int(x * scale))

    return {
        "id": f"c{year}",
        "siren": "552032534",
        "dateCloture": f"{year}-12-31",
        "typeBilan": "C",
        "confidentiality": conf,
        "deleted": False,
        "bilanSaisi": {
            "bilan": {
                "identite": {},
                "detail": {
                    "pages": [
                        {
                            "numero": "01",
                            "liasses": [
                                {"code": "CF", "m3": v(500_000), "m4": v(400_000)},
                                {"code": "CO", "m3": v(9_000_000)},
                            ],
                        },
                        {
                            "numero": "02",
                            "liasses": [
                                {"code": "DL", "m1": v(3_000_000), "m2": v(2_800_000)},
                                {"code": "DU", "m1": v(1_500_000), "m2": v(1_700_000)},
                                {"code": "DV", "m1": v(200_000)},
                            ],
                        },
                        {
                            "numero": "03",
                            "liasses": [
                                {
                                    "code": "FJ",
                                    "m1": v(7_000_000),
                                    "m2": v(1_000_000),
                                    "m3": v(8_000_000),
                                    "m4": v(7_500_000),
                                },
                                {"code": "GG", "m3": v(900_000), "m4": v(800_000)},
                                {"code": "GA", "m3": v(300_000), "m4": v(280_000)},
                            ],
                        },
                        {
                            "numero": "04",
                            "liasses": [{"code": "HN", "m1": v(600_000), "m2": v(550_000)}],
                        },
                    ]
                },
            }
        },
    }


def doc_s(year: int) -> dict:
    return {
        "id": f"s{year}",
        "dateCloture": f"{year}-06-30",
        "typeBilan": "S",
        "bilanSaisi": {
            "bilan": {
                "detail": {
                    "pages": [
                        {
                            "numero": "01",
                            "liasses": [
                                {"code": "142", "m3": "800000"},
                                {"code": "156", "m3": "400000"},
                                {"code": "084", "m3": "150000"},
                                {"code": "110", "m3": "2000000"},
                            ],
                        },
                        {
                            "numero": "02",
                            "liasses": [
                                {"code": "209", "m1": "300000", "m2": "250000"},
                                {"code": "210", "m1": "1700000", "m2": "1600000"},
                                {"code": "270", "m1": "180000", "m2": "150000"},
                                {"code": "254", "m1": "60000", "m2": "55000"},
                                {"code": "310", "m1": "120000", "m2": "100000"},
                            ],
                        },
                    ]
                }
            }
        },
    }


def test_parse_complete_accounts():
    p = parse_bilan_saisi(doc_c(2024))
    assert p.year == 2024 and p.kind == "C"
    assert p.values["revenue"] == 8_000_000 and p.previous["revenue"] == 7_500_000
    assert p.values["ebit"] == 900_000 and p.values["da"] == 300_000
    assert p.values["net_income"] == 600_000 and p.previous["net_income"] == 550_000
    assert p.values["debt"] == 1_700_000 and p.values["cash"] == 500_000
    assert "debt" not in p.previous  # poste de bilan : année N seulement


def test_parse_simplified_accounts_sums_revenue_lines():
    p = parse_bilan_saisi(doc_s(2024))
    assert p.kind == "S" and p.year == 2024
    assert p.values["revenue"] == 2_000_000 and p.previous["revenue"] == 1_850_000
    assert p.values["ebit"] == 180_000 and p.values["equity"] == 800_000


def test_parse_requires_closing_date():
    d = doc_c(2024)
    del d["dateCloture"]
    with pytest.raises(INPIError):
        parse_bilan_saisi(d)


def test_accounts_table_merges_years_and_builds_financials():
    table, bal, notes = accounts_table(
        [parse_bilan_saisi(doc_c(2024)), parse_bilan_saisi(doc_c(2023, scale=0.9))]
    )
    assert list(table.columns) == ["2022", "2023", "2024"]  # 2022 = colonne N-1 du bilan 2023
    assert table.loc["Chiffre d'affaires", "2024"] == pytest.approx(8.0)
    assert table.loc["Chiffre d'affaires", "2023"] == pytest.approx(7.2)  # bilan 2023 prioritaire
    assert table.loc["EBITDA", "2024"] == pytest.approx(1.2)  # 0,9 + 0,3
    assert table.loc["Investissements (capex)", "2024"] == pytest.approx(0.3)
    assert bal["debt"] == pytest.approx(1.7) and bal["cash"] == pytest.approx(0.5)
    assert any("Capex" in n for n in notes)
    fin = from_table(table, "Démo", bal["debt"], bal["cash"])
    assert fin.last("ebitda") == pytest.approx(1.2e6) and fin.net_debt == pytest.approx(1.2e6)


def test_accounts_table_confidential_income_statement():
    d = doc_c(2024)
    d["bilanSaisi"]["bilan"]["detail"]["pages"] = d["bilanSaisi"]["bilan"]["detail"]["pages"][:2]
    with pytest.raises(INPIError, match="confidentiel"):
        accounts_table([parse_bilan_saisi(d)])


class FakeINPI:
    def __init__(self):
        self.calls = []

    def __call__(self, url, params=None, headers=None, method="GET", json=None, timeout=20):
        self.calls.append((method, url, headers, json))
        if url.endswith("/sso/login"):
            assert json["username"] == "me@x.fr"
            return {"token": "T0K"}
        assert headers == {"Authorization": "Bearer T0K"}
        if url.endswith("/attachments"):
            return {
                "bilans": [
                    {"id": "p1", "dateCloture": "2024-12-31", "confidentiality": "Public"},
                    {"id": "p2", "dateCloture": "2023-12-31", "confidentiality": "Public"},
                ],
                "bilansSaisis": [
                    {"id": "c2024", "deleted": False, "dateCloture": "2024-12-31"},
                    {"id": "c2023", "deleted": False, "dateCloture": "2023-12-31"},
                    {"id": "old", "deleted": True, "dateCloture": "2019-12-31"},
                ],
            }
        if url.endswith("/bilans-saisis/c2024"):
            return doc_c(2024)
        if url.endswith("/bilans-saisis/c2023"):
            return doc_c(2023)
        raise AssertionError(f"appel inattendu {url}")


def test_client_logs_in_lists_and_parses():
    http = FakeINPI()
    table, bal, notes = INPIClient("me@x.fr", "pwd", http=http).accounts("552 032 534")
    assert list(table.columns) == ["2022", "2023", "2024"]
    urls = [c[1] for c in http.calls]
    assert urls[0].endswith("/sso/login") and "/companies/552032534/attachments" in urls[1]
    assert not any(u.endswith("/old") for u in urls)
    assert any("2 dépôt(s)" in n and "data.inpi.fr/entreprises/552032534" in n for n in notes)


def test_confidential_or_pdf_only_filings_explained():
    def http(url, params=None, headers=None, method="GET", json=None, timeout=20):
        if url.endswith("/sso/login"):
            return {"token": "T"}
        return {
            "bilans": [
                {"id": "a", "dateCloture": "2023-12-31", "confidentiality": "Confidentiel"},
                {"id": "b", "dateCloture": "2024-12-31", "confidentiality": "Confidentiel"},
            ],
            "bilansSaisis": [],
        }

    with pytest.raises(INPIError) as e:
        INPIClient("u", "p", http=http).accounts("123456789")
    msg = str(e.value)
    assert "2 dépôt(s)" in msg and "2023 à 2024" in msg and "dont 2 confidentiel(s)" in msg
    assert "0 disponible(s)" in msg and "data.inpi.fr/entreprises/123456789" in msg

    def none(url, params=None, headers=None, method="GET", json=None, timeout=20):
        return {"token": "T"} if url.endswith("/sso/login") else {}

    with pytest.raises(INPIError, match="Aucun compte annuel déposé"):
        INPIClient("u", "p", http=none).accounts("123456789")


def test_client_validation():
    with pytest.raises(INPIError, match="manquants"):
        INPIClient("", "")
    with pytest.raises(INPIError, match="9 chiffres"):
        INPIClient("a", "b", http=FakeINPI()).bilans_saisis("123")

    def no_token(*a, **k):
        return {}

    with pytest.raises(INPIError, match="jeton"):
        INPIClient("a", "b", http=no_token).login()


def test_search_companies_fr_parses_results():
    def fake(url, params=None, **kw):
        assert params["q"] == "bonne maman"
        return {
            "results": [
                {
                    "siren": "552032534",
                    "nom_complet": "ANDROS",
                    "etat_administratif": "A",
                    "siege": {"libelle_commune": "BIARS-SUR-CERE"},
                    "activite_principale": "10.39B",
                    "tranche_effectif_salarie": "52",
                    "finances": {"2022": {"ca": 1e9}, "2023": {"ca": 1.1e9}},
                },
                {
                    "siren": "123456789",
                    "nom_raison_sociale": "FERMEE SA",
                    "etat_administratif": "C",
                },
            ]
        }

    hits = search_companies_fr("bonne maman", get_json=fake)
    assert (
        hits[0].siren == "552032534" and hits[0].revenue == 1.1e9 and hits[0].revenue_year == "2023"
    )
    assert hits[1].name == "FERMEE SA" and not hits[1].active and math.isnan(hits[1].revenue)
    assert search_companies_fr("  ", get_json=fake) == []


def test_page_inpi_without_and_with_credentials(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import quantlab.valuation.inpi as inpi

    monkeypatch.setattr(
        inpi,
        "search_companies_fr",
        lambda q: search_companies_fr(
            q,
            get_json=lambda url, params=None, **k: {
                "results": [
                    {
                        "siren": "552032534",
                        "nom_complet": "DEMO SAS",
                        "siege": {"libelle_commune": "PARIS"},
                    }
                ]
            },
        ),
    )
    monkeypatch.setattr(
        inpi.INPIClient,
        "accounts",
        lambda self, siren: accounts_table(
            [parse_bilan_saisi(doc_c(2024)), parse_bilan_saisi(doc_c(2023))]
        ),
    )

    at = AppTest.from_file(str(PAGE), default_timeout=120).run()
    source = next(r for r in at.radio if r.label == "Source des comptes")
    source.set_value(next(o for o in source.options if "INPI" in o))
    at.run()
    at.text_input[0].set_value("demo")
    next(b for b in at.button if b.label == "Rechercher").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Identifiants INPI absents" in w.value for w in at.warning)

    at.secrets["inpi"] = {"username": "me@x.fr", "password": "pwd"}
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [mt.label for mt in at.metric]
    assert "Valeur des fonds propres (fourchette centrale)" in labels
