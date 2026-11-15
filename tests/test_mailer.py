import math
import re
import smtplib
from email import policy
from email.parser import BytesParser

import pytest

from quantlab.deals import APIConfig, DealsResult, MailError, SMTPConfig
from quantlab.deals.engine import Deal
from quantlab.deals.mailer import (
    DEFAULT_APP_URL,
    MAX_DEALS,
    api_payload,
    build_message,
    render_html,
    render_text,
    select_deals,
    send_daily_email,
    send_via_api,
    subject,
)

CFG = SMTPConfig("smtp.test", 465, "me@gmail.com", "pwd", "me@gmail.com", ("moi@exemple.fr",))


def deal(name="Veolia", ticker="VIE.PA", score=73.0, **kw) -> Deal:
    base = dict(
        ticker=ticker,
        name=name,
        sector="Industrials",
        currency="EUR",
        logo_url="https://www.google.com/s2/favicons?domain=veolia.com&sz=128",
        category="OPPORTUNITÉ",
        price=34.73,
        buy_price=43.41,
        intrinsic_value=62.02,
        upside=0.78,
        score=score,
        components={
            "Buffett": 80.0,
            "Qualité": 66.7,
            "Technique": 62.0,
            "Scénarios": 70.0,
            "Actualités": 50.0,
        },
        signal="Bon moment",
        target_6m=35.0,
        target_1y=35.42,
        target_1y_low=25.0,
        target_1y_high=48.0,
        prob_gain_1y=0.55,
        prob_drawdown_20_1y=0.57,
        volatility=0.22,
        max_drawdown=-0.3,
        beta=0.8,
        sharpe_3y=0.9,
        fcf_yield=0.2,
        roe=0.12,
        rsi=77.0,
        above_ma200=True,
        backtest={},
        reasons=["Passe les 3 tests Buffett.", "Tendance haussière."],
        risks=["Surachetée à court terme (RSI 77)."],
    )
    base.update(kw)
    return Deal(**base)


def result(deals, date="2026-11-13") -> DealsResult:
    return DealsResult(
        date=date,
        generated_at=f"{date}T19:12",
        universe_size=93,
        analysed=93,
        category_counts={"OPPORTUNITÉ": 5, "À SURVEILLER": 4},
        deals=deals,
        errors={},
    )


# ----------------------------------------------------------------------------- configuration


def test_config_from_env_defaults_to_gmail_ssl():
    cfg = SMTPConfig.from_env(
        {"MAIL_USERNAME": "a@gmail.com", "MAIL_PASSWORD": "abcd efgh ijkl mnop"}
    )
    assert cfg.host == "smtp.gmail.com" and cfg.port == 465 and cfg.use_ssl
    assert cfg.password == "abcdefghijklmnop"  # les espaces du mot de passe Google sont retirés
    assert cfg.recipients == ("a@gmail.com",)  # à défaut, on s'écrit à soi-même


def test_config_multiple_recipients_and_starttls():
    cfg = SMTPConfig.from_env(
        {
            "MAIL_USERNAME": "a@x.fr",
            "MAIL_PASSWORD": "p",
            "MAIL_TO": "un@x.fr, deux@y.fr",
            "MAIL_PORT": "587",
        }
    )
    assert cfg.recipients == ("un@x.fr", "deux@y.fr") and not cfg.use_ssl


@pytest.mark.parametrize("env", [{}, {"MAIL_USERNAME": "a@x.fr"}, {"MAIL_PASSWORD": "p"}])
def test_config_missing_values_are_explained(env):
    with pytest.raises(MailError, match="Secrets|secrets|incomplète"):
        SMTPConfig.from_env(env)


# ----------------------------------------------------------------------------- contenu


def test_selection_and_subject():
    deals = [deal(score=73), deal("Bouygues", "EN.PA", 72), deal("Petite", "P.PA", 41)]
    r = result(deals)
    kept = select_deals(r, 60)
    assert [d.name for d in kept] == ["Veolia", "Bouygues"]
    assert subject(r, kept) == "quantlab · 2 bonnes affaires le 13.11.2026, dont Veolia (73/100)"
    assert subject(r, kept[:1]) == "quantlab · Veolia (73/100) le 13.11.2026"
    assert "aucune bonne affaire" in subject(r, [])


def test_text_version_has_key_figures():
    txt = render_text(result([deal()]), 60)
    assert "BONNES AFFAIRES DU 13.11.2026" in txt
    assert "1. Veolia (VIE.PA) — score 73/100" in txt
    assert "Cours 34.73 EUR · prix d'achat max 43.41 EUR" in txt
    assert "Prix médian à 1 an 35.42 EUR (+2%)" in txt
    assert "+ Passe les 3 tests Buffett." in txt and "- Surachetée" in txt
    assert DEFAULT_APP_URL in txt and "pas des conseils" in txt


def test_html_escapes_and_contains_figures():
    d = deal(name="Casino <Guichard> & Cie", reasons=["Marge « solide » & stable"])
    h = render_html(result([d]), 60)
    assert "Casino &lt;Guichard&gt; &amp; Cie" in h and "<Guichard>" not in h
    assert "&amp; stable" in h
    assert "34.73 EUR" in h and "43.41 EUR" in h and "73" in h
    assert h.lstrip().startswith("<!doctype html>") and h.rstrip().endswith("</html>")


def test_html_empty_day_and_overflow_list():
    empty = render_html(result([deal(score=20)]), 60)
    assert "Aucune action n'atteint 60/100" in empty
    many = [deal(name=f"Société {i}", score=90 - i) for i in range(MAX_DEALS + 3)]
    h = render_html(result(many), 60)
    assert f"{MAX_DEALS + 1}. Société" not in h  # au-delà du maximum, pas de fiche
    assert "Également au-dessus du seuil" in h and f"Société {MAX_DEALS}" in h


def test_html_handles_missing_target():
    h = render_html(result([deal(target_1y=math.nan)]), 60)
    assert "Prix médian à 1 an" not in h and "nan" not in h.lower()


# ----------------------------------------------------------------------------- message


def test_message_is_multipart_with_text_and_html():
    msg = build_message(result([deal()]), CFG, 60)
    assert msg["To"] == "moi@exemple.fr" and "quantlab" in msg["From"]
    assert msg["Auto-Submitted"] == "auto-generated" and msg["Message-ID"]
    raw = msg.as_bytes()
    parsed = BytesParser(policy=policy.default).parsebytes(raw)
    types = {p.get_content_type() for p in parsed.walk()}
    assert {"text/plain", "text/html"} <= types
    body = parsed.get_body(preferencelist=("plain",)).get_content()
    assert "Veolia" in body
    # Un sujet non-ASCII doit rester lisible une fois encodé.
    msg2 = build_message(result([deal(name="Société Générale")]), CFG, 60)
    assert (
        "Société Générale"
        in BytesParser(policy=policy.default).parsebytes(msg2.as_bytes())["Subject"]
    )


# ----------------------------------------------------------------------------- envoi


class FakeSMTP:
    instances: list["FakeSMTP"] = []

    def __init__(self, host, port, fail=None):
        self.host, self.port, self.fail = host, port, fail
        self.logged_in = None
        self.sent = []
        self.quit_called = False
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.quit_called = True

    def login(self, user, pwd):
        if self.fail:
            raise self.fail
        self.logged_in = (user, pwd)

    def send_message(self, msg):
        self.sent.append(msg)


def test_send_uses_credentials_and_closes_connection():
    FakeSMTP.instances.clear()
    out = send_daily_email(result([deal()]), CFG, 60, smtp_factory=FakeSMTP)
    srv = FakeSMTP.instances[0]
    assert srv.logged_in == ("me@gmail.com", "pwd") and len(srv.sent) == 1
    assert srv.quit_called and (srv.host, srv.port) == ("smtp.test", 465)
    assert "moi@exemple.fr" in out and "1 action" in out


def test_send_explains_gmail_app_password():
    err = smtplib.SMTPAuthenticationError(535, b"Username and Password not accepted")
    with pytest.raises(MailError, match="mot de passe d'application"):
        send_daily_email(
            result([deal()]), CFG, 60, smtp_factory=lambda h, p: FakeSMTP(h, p, fail=err)
        )


def test_send_wraps_network_errors():
    with pytest.raises(MailError, match="Envoi impossible"):
        send_daily_email(
            result([deal()]),
            CFG,
            60,
            smtp_factory=lambda h, p: FakeSMTP(h, p, fail=OSError("réseau")),
        )


def test_password_never_appears_in_message_or_report():
    FakeSMTP.instances.clear()
    secret = "tr3s-secret-abcd"
    cfg = SMTPConfig("h", 465, "me@gmail.com", secret, "me@gmail.com", ("moi@x.fr",))
    out = send_daily_email(result([deal()]), cfg, 60, smtp_factory=FakeSMTP)
    assert secret not in out
    assert secret not in FakeSMTP.instances[0].sent[0].as_string()


def test_workflow_runs_in_the_evening_and_sends_mail():
    wf = (
        __import__("pathlib").Path(__file__).parents[1]
        / ".github"
        / "workflows"
        / "daily-deals.yml"
    ).read_text(encoding="utf-8")
    cron = re.search(r'cron:\s*"(\d+)\s+(\d+)', wf)
    assert cron, "pas de planification trouvée"
    hour = int(cron.group(2))
    assert 17 <= hour <= 19, f"{hour}h UTC n'est pas une heure de soirée à Paris"
    assert "--email" in wf
    for secret in ("MAIL_API_KEY", "MAIL_FROM", "MAIL_USERNAME", "MAIL_PASSWORD", "MAIL_TO"):
        assert f"secrets.{secret}" in wf
    assert "$MAIL_API_KEY" in wf, "l'envoi doit s'activer avec la seule clé d'API"
    assert "password" not in wf.lower().replace("mail_password", "")


# ----------------------------------------------------------------------------- secours de port


def test_attempts_order_and_fallback_mode():
    ssl_cfg = SMTPConfig("h", 465, "u", "p", "u", ("x@y.fr",), use_ssl=True)
    tls_cfg = SMTPConfig("h", 587, "u", "p", "u", ("x@y.fr",), use_ssl=False)
    assert ssl_cfg.attempts() == [(465, True), (587, False)]
    assert tls_cfg.attempts() == [(587, False), (465, True)]


def test_falls_back_to_the_other_port():
    FakeSMTP.instances.clear()
    calls = []

    def factory(host, port):
        calls.append(port)
        # le port 465 est bloqué, le 587 répond
        return FakeSMTP(
            host, port, fail=OSError("Connection unexpectedly closed") if port == 465 else None
        )

    logs = []
    out = send_daily_email(result([deal()]), CFG, 60, smtp_factory=factory, on_log=logs.append)
    assert calls == [465, 587]
    assert "587" in out and "STARTTLS" in out and "E-mail envoyé" in out
    assert len(FakeSMTP.instances[-1].sent) == 1
    assert len(logs) == 2 and "465" in logs[0] and "587" in logs[1]


def test_authentication_error_stops_immediately():
    calls = []
    err = smtplib.SMTPAuthenticationError(535, b"Username and Password not accepted")

    def factory(host, port):
        calls.append(port)
        return FakeSMTP(host, port, fail=err)

    with pytest.raises(MailError, match="mot de passe d'application"):
        send_daily_email(result([deal()]), CFG, 60, smtp_factory=factory)
    assert calls == [465], "un refus d'identifiants ne doit pas déclencher de seconde tentative"


def test_both_ports_failing_reports_each_attempt():
    def factory(host, port):
        return FakeSMTP(host, port, fail=OSError("Connection unexpectedly closed"))

    with pytest.raises(MailError) as exc:
        send_daily_email(result([deal()]), CFG, 60, smtp_factory=factory)
    msg = str(exc.value)
    assert "smtp.test:465" in msg and "smtp.test:587" in msg
    assert "OSError" in msg and "SMTP sortant" in msg


def test_connect_builds_starttls_session(monkeypatch):
    """Sur le port 587, il faut EHLO, STARTTLS puis EHLO à nouveau."""
    import quantlab.deals.mailer as mailer

    steps = []

    class Server:
        def __init__(self, host, port, timeout=None):
            steps.append(("connect", port))

        def ehlo(self):
            steps.append(("ehlo", None))

        def starttls(self, context=None):
            steps.append(("starttls", bool(context)))

    monkeypatch.setattr(mailer.smtplib, "SMTP", Server)
    mailer.connect("smtp.test", 587, use_ssl=False)
    assert steps == [("connect", 587), ("ehlo", None), ("starttls", True), ("ehlo", None)]

    ssl_steps = []
    monkeypatch.setattr(
        mailer.smtplib,
        "SMTP_SSL",
        lambda host, port, context=None, timeout=None: ssl_steps.append((port, bool(context))),
    )
    mailer.connect("smtp.test", 465, use_ssl=True)
    assert ssl_steps == [(465, True)]


# ----------------------------------------------------------------------------- envoi HTTPS


API = APIConfig("clef-secrete", "moi@gmail.com", ("moi@exemple.fr", "autre@exemple.fr"))


class FakeResponse:
    def __init__(self, status_code=201, body=None, text=""):
        self.status_code = status_code
        self._body = body
        self.text = text

    def json(self):
        if self._body is None:
            raise ValueError("pas de JSON")
        return self._body


def test_api_config_from_env_and_fallback():
    assert APIConfig.from_env({"MAIL_USERNAME": "a@x.fr"}) is None  # pas de clé : SMTP
    cfg = APIConfig.from_env(
        {"MAIL_API_KEY": " k ", "MAIL_FROM": "envoi@x.fr", "MAIL_TO": "un@y.fr, deux@z.fr"}
    )
    assert cfg.api_key == "k" and cfg.sender == "envoi@x.fr"
    assert cfg.recipients == ("un@y.fr", "deux@z.fr") and cfg.endpoint.startswith("https://")
    # À défaut de MAIL_FROM, l'adresse SMTP sert d'expéditeur et de destinataire.
    solo = APIConfig.from_env({"MAIL_API_KEY": "k", "MAIL_USERNAME": "a@x.fr"})
    assert solo.sender == "a@x.fr" and solo.recipients == ("a@x.fr",)
    with pytest.raises(MailError, match="MAIL_FROM"):
        APIConfig.from_env({"MAIL_API_KEY": "k"})


def test_api_payload_carries_both_formats():
    payload = api_payload(result([deal()]), API, 60, DEFAULT_APP_URL)
    assert payload["sender"] == {"email": "moi@gmail.com", "name": "quantlab"}
    assert payload["to"] == [{"email": "moi@exemple.fr"}, {"email": "autre@exemple.fr"}]
    assert "Veolia" in payload["subject"]
    assert payload["htmlContent"].lstrip().startswith("<!doctype html>")
    assert "BONNES AFFAIRES" in payload["textContent"]


def test_api_send_sets_key_header_and_reports():
    seen = {}

    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, json=json, headers=headers)
        return FakeResponse(201, {"messageId": "abc"})

    out = send_via_api(result([deal()]), API, 60, post=post)
    assert seen["headers"]["api-key"] == "clef-secrete"
    assert seen["url"].startswith("https://")
    assert "moi@exemple.fr" in out and "1 action" in out


@pytest.mark.parametrize(
    "code,body,expected",
    [
        (401, {"message": "Key not found"}, "Clé d'API refusée"),
        (403, {"message": "forbidden"}, "Clé d'API refusée"),
        (400, {"message": "Sender not valid"}, "n'est pas encore validée"),
        (500, None, "Envoi refusé par le service"),
    ],
)
def test_api_errors_are_explained(code, body, expected):
    def post(url, json=None, headers=None, timeout=None):
        return FakeResponse(code, body, text="détail brut")

    with pytest.raises(MailError, match=expected):
        send_via_api(result([deal()]), API, 60, post=post)


def test_api_never_leaks_the_key_in_errors():
    def post(url, json=None, headers=None, timeout=None):
        return FakeResponse(401, {"message": "Key not found"})

    with pytest.raises(MailError) as exc:
        send_via_api(result([deal()]), API, 60, post=post)
    assert "clef-secrete" not in str(exc.value)

    def boom(url, json=None, headers=None, timeout=None):
        raise ConnectionError("clef-secrete leaked in transport error")

    with pytest.raises(MailError) as exc2:
        send_via_api(result([deal()]), API, 60, post=boom)
    assert "clef-secrete" not in str(exc2.value) and "injoignable" in str(exc2.value)


def test_send_daily_email_prefers_the_api(monkeypatch):
    monkeypatch.setenv("MAIL_API_KEY", "k")
    monkeypatch.setenv("MAIL_FROM", "envoi@x.fr")
    monkeypatch.setenv("MAIL_TO", "moi@y.fr")
    FakeSMTP.instances.clear()
    logs = []
    out = send_daily_email(
        result([deal()]),
        None,
        60,
        post=lambda url, json=None, headers=None, timeout=None: FakeResponse(201, {}),
        smtp_factory=FakeSMTP,
        on_log=logs.append,
    )
    assert "moi@y.fr" in out and FakeSMTP.instances == []
    assert any("API HTTPS" in line for line in logs)


def test_send_daily_email_uses_smtp_without_api_key(monkeypatch):
    monkeypatch.delenv("MAIL_API_KEY", raising=False)
    monkeypatch.setenv("MAIL_USERNAME", "me@gmail.com")
    monkeypatch.setenv("MAIL_PASSWORD", "pwd")
    monkeypatch.setenv("MAIL_TO", "moi@y.fr")
    FakeSMTP.instances.clear()
    out = send_daily_email(result([deal()]), None, 60, smtp_factory=FakeSMTP)
    assert FakeSMTP.instances and "E-mail envoyé" in out


RESEND = APIConfig(
    "re_secret",
    "quantlab@resend.dev",
    ("moi@exemple.fr",),
    endpoint="https://api.resend.com/emails",
)


def test_provider_detected_from_endpoint():
    assert API.provider == "brevo" and RESEND.provider == "resend"
    assert API.headers()["api-key"] == "clef-secrete"
    assert "Authorization" not in API.headers()
    assert RESEND.headers()["Authorization"] == "Bearer re_secret"
    assert "api-key" not in RESEND.headers()


def test_resend_payload_shape():
    payload = api_payload(result([deal()]), RESEND, 60, DEFAULT_APP_URL)
    assert payload["from"] == "quantlab <quantlab@resend.dev>"
    assert payload["to"] == ["moi@exemple.fr"]
    assert payload["html"].lstrip().startswith("<!doctype html>")
    assert "BONNES AFFAIRES" in payload["text"]
    assert "sender" not in payload and "htmlContent" not in payload


def test_resend_send_succeeds_on_200():
    seen = {}

    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, headers=headers)
        return FakeResponse(200, {"id": "abc"})

    out = send_via_api(result([deal()]), RESEND, 60, post=post)
    assert "moi@exemple.fr" in out and seen["headers"]["Authorization"].startswith("Bearer ")
