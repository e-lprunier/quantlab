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


def send_daily_email(
    result: DealsResult,
    cfg: SMTPConfig | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    app_url: str = DEFAULT_APP_URL,
    smtp_factory: Callable | None = None,
) -> str:
    """Envoie le message et renvoie une ligne de compte rendu. Lève MailError en cas d'échec."""
    cfg = cfg or SMTPConfig.from_env()
    msg = build_message(result, cfg, threshold, app_url)
    try:
        if smtp_factory is not None:
            server = smtp_factory(cfg.host, cfg.port)
        elif cfg.use_ssl:
            server = smtplib.SMTP_SSL(
                cfg.host, cfg.port, context=ssl.create_default_context(), timeout=30
            )
        else:
            server = smtplib.SMTP(cfg.host, cfg.port, timeout=30)
        with server:
            if not cfg.use_ssl:
                server.starttls(context=ssl.create_default_context())
            server.login(cfg.username, cfg.password)
            server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        raise MailError(
            "Connexion au serveur de messagerie refusée. Pour Gmail, il faut la validation en "
            "deux étapes et un mot de passe d'application (16 caractères), pas le mot de passe "
            f"habituel. Détail : {exc.smtp_code}."
        ) from exc
    except (smtplib.SMTPException, OSError) as exc:
        raise MailError(f"Envoi impossible : {exc}") from exc
    kept = len(select_deals(result, threshold))
    return f"E-mail envoyé à {', '.join(cfg.recipients)} ({kept} action(s))."
