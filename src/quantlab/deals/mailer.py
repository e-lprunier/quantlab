"""Envoi par e-mail des bonnes affaires du jour (HTML + texte brut).

Le message reprend ce qu'affiche l'onglet « quantlab tool » : pour chaque action au-dessus du
seuil, le logo, le cours, le prix d'achat max, le prix médian des scénarios à 1 an, le score et
ses composantes, les raisons d'acheter maintenant et les points de vigilance.

Les identifiants ne sont jamais dans le code : ils viennent des variables d'environnement
(secrets GitHub Actions). Voir `SMTPConfig.from_env`.

Les clients de messagerie ignorent les feuilles de style externes : la mise en forme est donc
en style sur chaque balise, avec des tableaux pour la mise en page.
"""

from __future__ import annotations

import html
import math
import os
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid
from typing import Callable

from quantlab.deals.engine import WEIGHTS, Deal, DealsResult

DEFAULT_API_URL = "https://api.brevo.com/v3/smtp/email"  # Brevo : 300 envois/jour gratuits
DEFAULT_THRESHOLD = 60.0
DEFAULT_APP_URL = "https://quantlab-ds.streamlit.app/quantlab-tool"
MAX_DEALS = 8  # au-delà, le message devient trop long : les autres sont listés en une ligne

# Charte quantlab (voir DESIGN.md)
PAPER = "#F4F6F4"
PAPER_DARK = "#E8ECE8"
INK = "#16243A"
INK_MUTED = "#55606E"
PRUSSIAN = "#1F4E79"
RULE = "#CBD3CC"
GAIN = "#1D7A4E"
LOSS = "#B3261E"
CAUTION = "#A86A12"

FONT = "'IBM Plex Sans', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
SERIF = "'Newsreader', Georgia, 'Times New Roman', serif"


class MailError(RuntimeError):
    """Erreur d'envoi, avec un message lisible (jamais le mot de passe)."""


@dataclass(frozen=True)
class SMTPConfig:
    host: str
    port: int
    username: str
    password: str
    sender: str
    recipients: tuple[str, ...]
    sender_name: str = "quantlab"
    use_ssl: bool = True

    def attempts(self) -> list[tuple[int, bool]]:
        """Port configuré d'abord, puis l'autre mode chiffré en secours."""
        first = (self.port, self.use_ssl)
        other = (587, False) if self.use_ssl else (465, True)
        return [first] if first == other else [first, other]

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> SMTPConfig:
        """Lit la configuration dans l'environnement (secrets GitHub Actions).

        MAIL_USERNAME   adresse Gmail d'envoi
        MAIL_PASSWORD   mot de passe d'application Google (16 caractères)
        MAIL_TO         destinataire(s), séparés par des virgules
        MAIL_HOST/PORT  facultatif (par défaut smtp.gmail.com:465)
        """
        env = os.environ if env is None else env
        user = (env.get("MAIL_USERNAME") or "").strip()
        pwd = (env.get("MAIL_PASSWORD") or "").replace(" ", "")
        to = [x.strip() for x in (env.get("MAIL_TO") or user).split(",") if x.strip()]
        missing = [n for n, v in (("MAIL_USERNAME", user), ("MAIL_PASSWORD", pwd)) if not v]
        if missing or not to:
            raise MailError(
                "Configuration d'envoi incomplète : "
                + ", ".join(missing or ["MAIL_TO"])
                + ". Ajoute ces secrets dans GitHub (Settings > Secrets and variables > Actions)."
            )
        port = int(env.get("MAIL_PORT") or 465)
        return cls(
            host=(env.get("MAIL_HOST") or "smtp.gmail.com").strip(),
            port=port,
            username=user,
            password=pwd,
            sender=(env.get("MAIL_FROM") or user).strip(),
            recipients=tuple(to),
            use_ssl=port != 587,
        )


@dataclass(frozen=True)
class APIConfig:
    """Envoi par API HTTPS. GitHub Actions bloque le SMTP sortant, pas le port 443."""

    api_key: str
    sender: str
    recipients: tuple[str, ...]
    endpoint: str = DEFAULT_API_URL
    sender_name: str = "quantlab"

    @property
    def provider(self) -> str:
        """Déduit le fournisseur de l'URL : chacun attend un format de requête différent."""
        return "resend" if "resend." in self.endpoint else "brevo"

    def headers(self) -> dict[str, str]:
        auth = (
            {"Authorization": f"Bearer {self.api_key}"}
            if self.provider == "resend"
            else {"api-key": self.api_key}
        )
        return {"accept": "application/json", "content-type": "application/json", **auth}

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> APIConfig | None:
        """Renvoie None si aucune clé d'API n'est configurée (on retombe sur le SMTP)."""
        env = os.environ if env is None else env
        key = (env.get("MAIL_API_KEY") or "").strip()
        if not key:
            return None
        sender = (env.get("MAIL_FROM") or env.get("MAIL_USERNAME") or "").strip()
        to = [x.strip() for x in (env.get("MAIL_TO") or sender).split(",") if x.strip()]
        if not sender or not to:
            raise MailError(
                "Avec MAIL_API_KEY, il faut aussi MAIL_FROM (l'adresse d'envoi validée chez le "
                "fournisseur) et MAIL_TO (le ou les destinataires)."
            )
        return cls(
            api_key=key,
            sender=sender,
            recipients=tuple(to),
            endpoint=(env.get("MAIL_API_URL") or DEFAULT_API_URL).strip(),
        )


def api_payload(result: DealsResult, cfg: APIConfig, threshold: float, app_url: str) -> dict:
    deals = select_deals(result, threshold)
    title = subject(result, deals)
    html = render_html(result, threshold, app_url)
    text = render_text(result, threshold, app_url)
    if cfg.provider == "resend":
        return {
            "from": f"{cfg.sender_name} <{cfg.sender}>",
            "to": list(cfg.recipients),
            "subject": title,
            "html": html,
            "text": text,
        }
    return {
        "sender": {"email": cfg.sender, "name": cfg.sender_name},
        "to": [{"email": r} for r in cfg.recipients],
        "subject": title,
        "htmlContent": html,
        "textContent": text,
    }


def send_via_api(
    result: DealsResult,
    cfg: APIConfig,
    threshold: float = DEFAULT_THRESHOLD,
    app_url: str = DEFAULT_APP_URL,
    post: Callable | None = None,
) -> str:
    """Envoi par API HTTPS. La clé n'apparaît jamais dans les messages d'erreur."""
    payload = api_payload(result, cfg, threshold, app_url)
    headers = cfg.headers()
    if post is None:
        import requests

        post = requests.post
    try:
        response = post(cfg.endpoint, json=payload, headers=headers, timeout=30)
    except Exception as exc:  # noqa: BLE001
        raise MailError(f"Service d'envoi injoignable : {type(exc).__name__}.") from exc

    code = getattr(response, "status_code", 0)
    if code in (200, 201, 202):
        kept = len(select_deals(result, threshold))
        return f"E-mail envoyé à {', '.join(cfg.recipients)} ({kept} action(s))."
    detail = ""
    try:
        body = response.json()
        detail = str(body.get("message") or body)[:200]
    except Exception:  # noqa: BLE001
        detail = str(getattr(response, "text", ""))[:200]
    if code in (401, 403):
        raise MailError(f"Clé d'API refusée par le service d'envoi ({code}). {detail}")
    if code == 400:
        raise MailError(
            "Envoi refusé (400). Le plus souvent, l'adresse d'envoi (MAIL_FROM) n'est pas encore "
            f"validée chez le fournisseur. {detail}"
        )
    raise MailError(f"Envoi refusé par le service ({code}). {detail}")


# ----------------------------------------------------------------------------- mise en forme


def _money(x: float, ccy: str = "", digits: int = 2) -> str:
    if x is None or not math.isfinite(x):
        return "n/d"
    return f"{x:,.{digits}f}".replace(",", " ") + (f" {ccy}" if ccy else "")


def _pct(x: float, digits: int = 0) -> str:
    return "n/d" if x is None or not math.isfinite(x) else f"{x:+.{digits}%}"


def _score_color(score: float) -> str:
    return GAIN if score >= 70 else "#4C8B62" if score >= 60 else CAUTION


def subject(result: DealsResult, deals: list[Deal]) -> str:
    day = ".".join(reversed(result.date.split("-")))  # AAAA-MM-JJ -> JJ.MM.AAAA
    if not deals:
        return f"quantlab · aucune bonne affaire le {day}"
    best = deals[0]
    if len(deals) == 1:
        return f"quantlab · {best.name} ({best.score:.0f}/100) le {day}"
    return (
        f"quantlab · {len(deals)} bonnes affaires le {day}, dont {best.name} ({best.score:.0f}/100)"
    )


def select_deals(result: DealsResult, threshold: float = DEFAULT_THRESHOLD) -> list[Deal]:
    return [d for d in result.deals if d.score >= threshold]


# ----------------------------------------------------------------------------- texte brut


def render_text(
    result: DealsResult, threshold: float = DEFAULT_THRESHOLD, app_url: str = DEFAULT_APP_URL
) -> str:
    deals = select_deals(result, threshold)
    day = ".".join(reversed(result.date.split("-")))
    lines = [f"BONNES AFFAIRES DU {day}", ""]
    if not deals:
        lines += [
            f"Aucune action n'atteint {threshold:.0f}/100 aujourd'hui.",
            "C'est fréquent quand le marché est cher : la méthode préfère ne rien proposer.",
            "",
        ]
    for i, d in enumerate(deals[:MAX_DEALS], start=1):
        lines.append(f"{i}. {d.name} ({d.ticker}) — score {d.score:.0f}/100")
        lines.append(
            f"   Cours {_money(d.price, d.currency)} · prix d'achat max "
            f"{_money(d.buy_price, d.currency)}"
        )
        if math.isfinite(d.target_1y):
            lines.append(
                f"   Prix médian à 1 an {_money(d.target_1y, d.currency)} "
                f"({_pct(d.target_1y / d.price - 1)})"
            )
        for r in d.reasons[:3]:
            lines.append(f"   + {r}")
        for r in d.risks[:2]:
            lines.append(f"   - {r}")
        lines.append("")
    if len(deals) > MAX_DEALS:
        others = ", ".join(f"{d.name} ({d.score:.0f})" for d in deals[MAX_DEALS:])
        lines += [f"Également au-dessus du seuil : {others}.", ""]
    lines += [
        f"{result.analysed} actions analysées sur {result.universe_size}.",
        f"Tout le détail : {app_url}",
        "",
        "Pistes à étudier, pas des conseils en investissement.",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- HTML


def _chip(label: str, value: str, color: str = INK) -> str:
    return (
        f'<td style="padding:0 16px 8px 0;vertical-align:top">'
        f'<div style="font-size:11px;color:{INK_MUTED};letter-spacing:.02em">'
        f"{html.escape(label)}</div>"
        f'<div style="font-size:16px;color:{color};font-weight:600;line-height:1.3">'
        f"{html.escape(value)}</div></td>"
    )


def _deal_html(d: Deal, rank: int) -> str:
    ccy = d.currency
    logo = ""
    if d.logo_url:
        logo = (
            f'<img src="{html.escape(d.logo_url, quote=True)}" width="40" height="40" alt="" '
            f'style="border-radius:8px;background:#fff;border:1px solid {RULE};'
            'padding:4px;display:block">'
        )
    chips = [
        _chip("Cours", _money(d.price, ccy)),
        _chip("Prix d'achat max", _money(d.buy_price, ccy), PRUSSIAN),
    ]
    if math.isfinite(d.target_1y):
        chips.append(
            _chip(
                "Prix médian à 1 an",
                f"{_money(d.target_1y, ccy)} ({_pct(d.target_1y / d.price - 1)})",
                GAIN if d.target_1y >= d.price else LOSS,
            )
        )
    reasons = "".join(f'<li style="margin:0 0 4px">{html.escape(r)}</li>' for r in d.reasons[:3])
    risks = "".join(f'<li style="margin:0 0 4px">{html.escape(r)}</li>' for r in d.risks[:2])
    parts = [
        f'<ul style="margin:10px 0 0 18px;padding:0;font-size:13px;color:{INK};line-height:1.5">'
        f"{reasons}</ul>"
    ]
    if risks:
        parts.append(
            f'<div style="margin-top:10px;padding:8px 10px;background:{PAPER};'
            f'border-left:3px solid {CAUTION}">'
            f'<div style="font-size:11px;color:{INK_MUTED};margin-bottom:4px">'
            "Points de vigilance</div>"
            f'<ul style="margin:0 0 0 16px;padding:0;font-size:12px;color:{INK_MUTED};'
            f'line-height:1.5">{risks}</ul></div>'
        )
    badge = "Opportunité" if d.category == "OPPORTUNITÉ" else "À surveiller"
    return f"""
<table role="presentation" width="100%" cellpadding="0" cellspacing="0"
       style="border:1px solid {RULE};border-radius:8px;background:#fff;margin:0 0 14px">
  <tr><td style="padding:16px 18px">
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0">
      <tr>
        <td width="52" style="vertical-align:top;padding-right:12px">{logo}</td>
        <td style="vertical-align:top">
          <div style="font-family:{SERIF};font-size:19px;color:{INK};font-weight:500">
            {rank}. {html.escape(d.name)}</div>
          <div style="font-size:12px;color:{INK_MUTED};margin-top:2px">
            {html.escape(d.ticker)} · {html.escape(d.sector or "secteur n/d")} · {badge}</div>
        </td>
        <td width="62" style="vertical-align:top;text-align:right">
          <div style="display:inline-block;background:{_score_color(d.score)};color:#fff;
                      border-radius:8px;padding:6px 10px;text-align:center">
            <div style="font-size:20px;font-weight:700;line-height:1">{d.score:.0f}</div>
            <div style="font-size:10px;opacity:.9">/100</div></div>
        </td>
      </tr>
    </table>
    <table role="presentation" cellpadding="0" cellspacing="0"
           style="margin-top:14px;width:100%">
      <tr>{"".join(chips)}</tr>
    </table>
    {"".join(parts)}
  </td></tr>
</table>"""


def render_html(
    result: DealsResult, threshold: float = DEFAULT_THRESHOLD, app_url: str = DEFAULT_APP_URL
) -> str:
    deals = select_deals(result, threshold)
    day = ".".join(reversed(result.date.split("-")))
    counts = result.category_counts
    if deals:
        body = "".join(_deal_html(d, i) for i, d in enumerate(deals[:MAX_DEALS], start=1))
    else:
        body = (
            f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            f'style="border:1px solid {RULE};border-radius:8px;background:#fff">'
            f'<tr><td style="padding:18px;font-size:14px;color:{INK};line-height:1.6">'
            f"Aucune action n'atteint {threshold:.0f}/100 aujourd'hui. C'est fréquent quand le "
            "marché est cher : la méthode préfère ne rien proposer plutôt que forcer."
            "</td></tr></table>"
        )
    extra = ""
    if len(deals) > MAX_DEALS:
        names = ", ".join(f"{html.escape(d.name)} ({d.score:.0f})" for d in deals[MAX_DEALS:])
        extra = (
            f'<p style="font-size:12px;color:{INK_MUTED};margin:0 0 14px">'
            f"Également au-dessus du seuil : {names}.</p>"
        )
    opp_n, watch_n = counts.get("OPPORTUNITÉ", 0), counts.get("À SURVEILLER", 0)
    methods = " + ".join(f"{w:.0%} {k.lower()}" for k, w in WEIGHTS.items())
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bonnes affaires du {day}</title></head>
<body style="margin:0;padding:0;background:{PAPER_DARK};font-family:{FONT};
             -webkit-font-smoothing:antialiased">
<div style="display:none;max-height:0;overflow:hidden;opacity:0">
  {len(deals)} action(s) au-dessus de {threshold:.0f}/100 sur {result.analysed} analysées.</div>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0"
       style="background:{PAPER_DARK}">
<tr><td align="center">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0"
         style="max-width:620px;width:100%">
    <tr><td style="padding:20px 14px 18px">
      <div style="font-family:{SERIF};font-size:30px;color:{INK};letter-spacing:-.02em;
                  line-height:1.15">Bonnes affaires du {day}</div>
      <div style="font-size:13px;color:{INK_MUTED};margin-top:6px">
        {result.analysed} actions éligibles PEA analysées sur {result.universe_size} ·
        {opp_n} opportunité(s), {watch_n} à surveiller ·
        seuil {threshold:.0f}/100</div>
    </td></tr>
    <tr><td style="padding:0 14px">{body}{extra}</td></tr>
    <tr><td style="padding:6px 14px 0">
      <a href="{html.escape(app_url, quote=True)}"
         style="display:inline-block;background:{PRUSSIAN};color:#fff;text-decoration:none;
                padding:11px 18px;border-radius:6px;font-size:14px;font-weight:600">
        Ouvrir quantlab</a>
    </td></tr>
    <tr><td style="padding:22px 14px 24px">
      <p style="font-size:11px;color:{INK_MUTED};line-height:1.6;margin:14px 0 0;
                border-top:1px solid {RULE};padding-top:16px">
        Score sur 100 : {methods}. Seules les entreprises qui passent les trois tests Buffett et
        se paient sous leur vraie valeur estimée sont retenues. Le prix médian à 1 an vient de
        2 000 scénarios simulés : c'est une fourchette, pas une prévision.<br><br>
        Pistes à étudier, pas des conseils en investissement. Vérifie chaque entreprise avant
        d'acheter.</p>
    </td></tr>
  </table>
</td></tr></table>
</body></html>"""


# ----------------------------------------------------------------------------- envoi


def build_message(
    result: DealsResult,
    cfg: SMTPConfig,
    threshold: float = DEFAULT_THRESHOLD,
    app_url: str = DEFAULT_APP_URL,
) -> EmailMessage:
    deals = select_deals(result, threshold)
    msg = EmailMessage()
    msg["Subject"] = subject(result, deals)
    msg["From"] = formataddr((cfg.sender_name, cfg.sender))
    msg["To"] = ", ".join(cfg.recipients)
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="quantlab.local")
    msg["Auto-Submitted"] = "auto-generated"  # évite les réponses automatiques
    msg.set_content(render_text(result, threshold, app_url))
    msg.add_alternative(render_html(result, threshold, app_url), subtype="html")
    return msg


def connect(host: str, port: int, use_ssl: bool, timeout: int = 30):
    """Ouvre une connexion SMTP chiffrée : TLS direct (465) ou STARTTLS (587)."""
    context = ssl.create_default_context()
    if use_ssl:
        return smtplib.SMTP_SSL(host, port, context=context, timeout=timeout)
    server = smtplib.SMTP(host, port, timeout=timeout)
    server.ehlo()
    server.starttls(context=context)
    server.ehlo()
    return server


def auth_error_message(exc: smtplib.SMTPAuthenticationError) -> str:
    return (
        "Identifiants refusés par le serveur de messagerie. Pour Gmail, il faut la validation en "
        "deux étapes activée et un mot de passe d'application (16 caractères), pas le mot de "
        f"passe habituel. Détail : {exc.smtp_code}."
    )


def send_daily_email(
    result: DealsResult,
    cfg: SMTPConfig | APIConfig | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    app_url: str = DEFAULT_APP_URL,
    smtp_factory: Callable | None = None,
    on_log: Callable[[str], None] | None = None,
    post: Callable | None = None,
) -> str:
    """Envoie le message et renvoie une ligne de compte rendu.

    Deux chemins : une API HTTPS si MAIL_API_KEY est configurée (seule option quand l'hébergeur
    bloque le SMTP sortant, ce que fait GitHub Actions), sinon le SMTP classique.

    Certains hébergeurs bloquent un port SMTP mais pas l'autre : on essaie le port configuré,
    puis l'autre mode (465 en TLS direct, 587 en STARTTLS). Un refus d'identifiants arrête tout
    de suite, puisque réessayer ne changerait rien.
    """
    if isinstance(cfg, APIConfig):
        return send_via_api(result, cfg, threshold, app_url, post=post)
    if cfg is None:
        api = APIConfig.from_env()
        if api is not None:
            if on_log:
                on_log(f"Envoi via l'API HTTPS ({api.endpoint})…")
            return send_via_api(result, api, threshold, app_url, post=post)
        cfg = SMTPConfig.from_env()
    msg = build_message(result, cfg, threshold, app_url)
    failures: list[str] = []

    for port, use_ssl in cfg.attempts():
        label = f"{cfg.host}:{port} ({'TLS direct' if use_ssl else 'STARTTLS'})"
        if on_log:
            on_log(f"Tentative d'envoi via {label}…")
        try:
            server = (
                smtp_factory(cfg.host, port)
                if smtp_factory is not None
                else connect(cfg.host, port, use_ssl)
            )
            with server:
                server.login(cfg.username, cfg.password)
                server.send_message(msg)
        except smtplib.SMTPAuthenticationError as exc:
            raise MailError(auth_error_message(exc)) from exc
        except (smtplib.SMTPException, OSError) as exc:
            failures.append(f"{label} → {type(exc).__name__}: {exc}")
            continue
        kept = len(select_deals(result, threshold))
        return f"E-mail envoyé à {', '.join(cfg.recipients)} via {label} ({kept} action(s))."

    raise MailError(
        "Envoi impossible, aucun port n'a abouti. "
        + " ; ".join(failures)
        + ". Si les deux échouent sur une connexion fermée, l'hébergeur bloque sans doute le "
        "SMTP sortant : il faudra passer par un service d'envoi en HTTPS."
    )
