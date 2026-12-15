"""
Mobile-first Streamlit dashboard for the live options swing-trading BUY scanner.
Includes:
- Stacked touch-friendly BUY signal cards with exact signal sources/drivers
- Interactive 3-panel Plotly chart (Candles + 50/200 SMA, Daily RSI, 5D FINRA Shadow)
- Paper-tracking Scoreboard (True BUY vs False BUY forward performance)
- Self-Improving weight tuner + ntfy.sh Android push notifications + Discord alerts
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from scanner import (
    DEFAULT_WATCHLIST,
    DEFAULT_WEIGHTS,
    SIGNAL_LOG_FILE,
    ScanResult,
    compute_self_tuned_weights,
    evaluate_scoreboard,
    load_weights,
    log_signals_to_csv,
    save_weights,
    scan_watchlist,
    send_discord_alert,
    send_ntfy_alert,
    send_test_ntfy,
)

st.set_page_config(
    page_title="Swing Scanner",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Mobile-first dark styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        max-width: 760px !important;
    }
    .signal-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .signal-card-buy {
        border-left: 4px solid #22c55e;
    }
    .signal-card-watch {
        border-left: 4px solid #475569;
    }
    .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-right: 6px;
    }
    .badge-buy { background: #14532d; color: #86efac; }
    .badge-watch { background: #1e293b; color: #cbd5e1; }
    .badge-pass { background: #064e3b; color: #6ee7b7; }
    .badge-warn { background: #78350f; color: #fde68a; }
    .badge-true { background: #14532d; color: #86efac; }
    .badge-false { background: #7f1d1d; color: #fca5a5; }
    .badge-open { background: #1e3a8a; color: #93c5fd; }
    .card-meta {
        color: #9ca3af;
        font-size: 0.84rem;
        margin-top: 6px;
        line-height: 1.45;
    }
    .card-drivers {
        background: #0f172a;
        border-radius: 8px;
        padding: 8px 10px;
        margin-top: 8px;
        font-size: 0.82rem;
        color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _parse_watchlist(raw: str) -> list[str]:
    tokens = raw.replace("\n", ",").replace(" ", ",").split(",")
    return list(dict.fromkeys(t.strip().upper() for t in tokens if t.strip()))


def _build_ticker_chart(res: ScanResult) -> go.Figure:
    """Mobile-friendly 3-panel Plotly chart."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.09,
        row_heights=[0.52, 0.24, 0.24],
        subplot_titles=(
            f"{res.ticker} Price & 50/200 SMA",
            "Wilder's RSI(14) Daily",
            "5D FINRA Shadow Short %",
        ),
    )

    df = res.daily_df
    if not df.empty:
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
                increasing_line_color="#22c55e",
                decreasing_line_color="#ef4444",
            ),
            row=1,
            col=1,
        )
        if "SMA_50" in df.columns and df["SMA_50"].notna().any():
            fig.add_trace(
                go.Scatter(x=df.index, y=df["SMA_50"], mode="lines", name="50 SMA", line=dict(color="#3b82f6", width=1.5)),
                row=1,
                col=1,
            )
        if "SMA_200" in df.columns and df["SMA_200"].notna().any():
            fig.add_trace(
                go.Scatter(x=df.index, y=df["SMA_200"], mode="lines", name="200 SMA", line=dict(color="#f59e0b", width=1.7)),
                row=1,
                col=1,
            )
        if "RSI_14" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["RSI_14"], mode="lines", name="RSI(14)", line=dict(color="#a855f7", width=1.8)),
                row=2,
                col=1,
            )
            fig.add_hline(y=30, line_dash="dash", line_color="#22c55e", opacity=0.6, row=2, col=1)
            fig.add_hline(y=45, line_dash="dot", line_color="#94a3b8", opacity=0.6, row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", opacity=0.6, row=2, col=1)
            fig.update_yaxes(range=[10, 90], row=2, col=1)

    if res.shadow_daily_series:
        s_dates = [d[5:] for d, _ in res.shadow_daily_series]
        s_pcts = [round(v * 100.0, 1) for _, v in res.shadow_daily_series]
        bar_colors = ["#22c55e" if p >= 50.0 else "#60a5fa" for p in s_pcts]
        fig.add_trace(
            go.Bar(
                x=s_dates,
                y=s_pcts,
                name="FINRA %",
                marker_color=bar_colors,
                text=[f"{p:.0f}%" for p in s_pcts],
                textposition="outside",
            ),
            row=3,
            col=1,
        )
        fig.add_hline(y=50, line_dash="dash", line_color="#f59e0b", opacity=0.7, row=3, col=1)
        fig.update_yaxes(range=[0, max(75, max(s_pcts) + 14)], row=3, col=1)

    fig.update_layout(
        height=680,
        margin=dict(l=8, r=8, t=38, b=16),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        template="plotly_dark",
    )
    return fig


def _run_or_get_scan(
    tickers: list[str],
    threshold: float,
    weights: dict[str, float],
    ntfy_topic: str,
    discord_webhook: str,
    enable_alerts: bool,
    force_refresh: bool,
    auto_refresh_enabled: bool,
) -> list[ScanResult]:
    key = (tuple(tickers), tuple(sorted(weights.items())))
    now = datetime.now()
    last_dt: datetime | None = st.session_state.get("last_scan_dt")
    is_stale = auto_refresh_enabled and last_dt is not None and (now - last_dt) >= timedelta(minutes=14, seconds=30)

    if force_refresh or is_stale or "last_results" not in st.session_state or st.session_state.get("last_key") != key:
        with st.spinner(f"Scanning {len(tickers)} tickers..."):
            results = scan_watchlist(tickers, weights=weights)
        st.session_state["last_results"] = results
        st.session_state["last_key"] = key
        st.session_state["last_scan_dt"] = now
    else:
        results = st.session_state["last_results"]

    logged = log_signals_to_csv(results, threshold=threshold, csv_path=SIGNAL_LOG_FILE)
    if logged > 0:
        st.toast(f"Logged {logged} new BUY signal(s) to Scoreboard")

    if enable_alerts:
        sent = 0
        for r in results:
            if not r.error and r.total_score >= threshold:
                if ntfy_topic.strip() and send_ntfy_alert(ntfy_topic, r):
                    sent += 1
                if discord_webhook.strip() and send_discord_alert(discord_webhook, r):
                    sent += 1
        if sent > 0:
            st.toast(f"Sent {sent} phone/Discord BUY alert(s)")

    return results


# ---------------------------------------------------------------------------
# Persistent Session Defaults
# ---------------------------------------------------------------------------
if "watchlist_text" not in st.session_state:
    st.session_state["watchlist_text"] = ", ".join(DEFAULT_WATCHLIST)
if "score_threshold" not in st.session_state:
    st.session_state["score_threshold"] = 75
if "auto_refresh" not in st.session_state:
    st.session_state["auto_refresh"] = False
if "only_buy" not in st.session_state:
    st.session_state["only_buy"] = False
if "ntfy_topic" not in st.session_state:
    st.session_state["ntfy_topic"] = ""
if "discord_webhook" not in st.session_state:
    st.session_state["discord_webhook"] = ""
if "enable_alerts" not in st.session_state:
    st.session_state["enable_alerts"] = True
if "selected_ticker" not in st.session_state:
    st.session_state["selected_ticker"] = DEFAULT_WATCHLIST[0]

w_state = load_weights()
active_weights = w_state["weights"]

st.markdown("### 📈 Swing Options Scanner")

tab_signals, tab_chart, tab_scoreboard, tab_improve = st.tabs(
    ["🔥 Signals", "📊 Chart", "🏆 Scoreboard", "🧠 Improve & Alerts"]
)

# ---------------------------------------------------------------------------
# TAB 4 (Read settings first or sync via session_state)
# ---------------------------------------------------------------------------
with tab_improve:
    st.subheader("🧠 Self-Improving Weights")
    st.caption(
        f"Active weights: **RSI {active_weights['rsi']:.0f}** · "
        f"**FINRA Shadow {active_weights['shadow']:.0f}** · "
        f"**Options & Trend {active_weights['options_trend']:.0f}**"
    )

    if st.button("Analyze Scoreboard & Compute Better Weights", use_container_width=True):
        with st.spinner("Evaluating historical BUY outcomes..."):
            sb_df, sb_stats = evaluate_scoreboard()
            tune = compute_self_tuned_weights(sb_df, active_weights)
        st.session_state["last_tune"] = (tune, sb_stats)

    if "last_tune" in st.session_state:
        tune, sb_stats = st.session_state["last_tune"]
        if tune["ready"]:
            rec = tune["recommended"]
            st.success(tune["reason"])
            st.write(
                f"Recommended weights: **RSI {rec['rsi']:.1f}** · "
                f"**Shadow {rec['shadow']:.1f}** · "
                f"**Options & Trend {rec['options_trend']:.1f}**"
            )
            edges = tune["edges"]
            st.caption(
                f"Predictive edge (TRUE vs FALSE BUYs): "
                f"RSI `{edges['rsi']:+.3f}` · Shadow `{edges['shadow']:+.3f}` · Options/Trend `{edges['options_trend']:+.3f}`"
            )
            if st.button("✅ Apply Self-Tuned Weights", use_container_width=True, type="primary"):
                save_weights(rec, auto_tune=w_state["auto_tune"], note="user_applied_tune", win_rate=sb_stats["win_rate_pct"])
                st.session_state.pop("last_results", None)
                st.rerun()
        else:
            st.info(tune["reason"])

    col_auto, col_reset = st.columns(2)
    with col_auto:
        auto_tune_toggle = st.toggle("Auto-tune on schedule", value=bool(w_state.get("auto_tune", False)))
        if auto_tune_toggle != bool(w_state.get("auto_tune", False)):
            save_weights(active_weights, auto_tune=auto_tune_toggle, note="toggle_auto_tune")
            st.rerun()
    with col_reset:
        if st.button("Reset 40/40/20", use_container_width=True):
            save_weights(DEFAULT_WEIGHTS, auto_tune=False, note="reset_default")
            st.session_state.pop("last_results", None)
            st.rerun()

    st.divider()
    st.subheader("🔔 Phone Push Notifications (ntfy.sh)")
    st.caption("Install the free **ntfy** app on your Nord N30, subscribe to any private topic name, and enter it below.")
    st.session_state["ntfy_topic"] = st.text_input(
        "ntfy.sh Topic Name",
        value=st.session_state["ntfy_topic"],
        placeholder="e.g. tyler-swing-alerts-9482",
    )
    if st.button("📲 Send Test Push to Phone", use_container_width=True):
        if send_test_ntfy(st.session_state["ntfy_topic"]):
            st.success("Test push sent! Check your Nord N30 notifications.")
        else:
            st.error("Could not send push. Enter a valid topic name and check your connection.")

    st.session_state["discord_webhook"] = st.text_input(
        "Discord Webhook URL (optional)",
        value=st.session_state["discord_webhook"],
        type="password",
        placeholder="https://discord.com/api/webhooks/...",
    )
    st.session_state["enable_alerts"] = st.checkbox(
        "Auto-notify when BUY signal pops (1x/day per ticker)",
        value=st.session_state["enable_alerts"],
    )

    st.divider()
    st.subheader("⚙️ Scanner Settings")
    st.session_state["score_threshold"] = st.slider(
        "BUY Score Threshold",
        min_value=0,
        max_value=100,
        value=st.session_state["score_threshold"],
        step=1,
    )
    st.session_state["auto_refresh"] = st.toggle(
        "Auto-refresh every 15 min",
        value=st.session_state["auto_refresh"],
    )
    st.session_state["watchlist_text"] = st.text_area(
        "Watchlist (comma or newline separated)",
        value=st.session_state["watchlist_text"],
        height=95,
    )

tickers = _parse_watchlist(st.session_state["watchlist_text"])


def _render_signals_tab(force_refresh: bool) -> list[ScanResult]:
    results = _run_or_get_scan(
        tickers=tickers,
        threshold=st.session_state["score_threshold"],
        weights=active_weights,
        ntfy_topic=st.session_state["ntfy_topic"],
        discord_webhook=st.session_state["discord_webhook"],
        enable_alerts=st.session_state["enable_alerts"],
        force_refresh=force_refresh,
        auto_refresh_enabled=st.session_state["auto_refresh"],
    )

    threshold = st.session_state["score_threshold"]
    triggered = [r for r in results if not r.error and r.total_score >= threshold]
    passing = [r for r in triggered if r.option.safety_status == "Pass"]
    last_time = st.session_state["last_scan_dt"].strftime("%I:%M %p") if "last_scan_dt" in st.session_state else "—"

    m1, m2, m3 = st.columns(3)
    m1.metric("BUY Pops", len(triggered))
    m2.metric("Gate Pass", len(passing))
    m3.metric("Updated", last_time)

    st.session_state["only_buy"] = st.toggle("Show BUY signals only", value=st.session_state["only_buy"])
    shown = triggered if st.session_state["only_buy"] else results

    if not shown:
        st.info("No tickers currently above your BUY threshold. Lower the threshold in Improve & Alerts or show all tickers.")
        return results

    for r in shown:
        if r.error:
            st.error(f"**{r.ticker}**: {r.error}")
            continue

        is_buy = r.total_score >= threshold
        card_cls = "signal-card signal-card-buy" if is_buy else "signal-card signal-card-watch"
        sig_badge = '<span class="badge badge-buy">BUY</span>' if is_buy else '<span class="badge badge-watch">WATCH</span>'
        gate_cls = "badge-pass" if r.option.safety_status == "Pass" else "badge-warn"
        gate_badge = f'<span class="badge {gate_cls}">{r.option.safety_status.upper()}</span>'

        shadow_str = f"{r.shadow_5d_avg * 100:.1f}%" if r.shadow_5d_avg is not None else "N/A"
        hook = "↑" if r.hourly_rsi > r.hourly_rsi_prev else "↓"
        drivers_html = "<br>".join(f"• {d}" for d in r.source_reasons) if r.source_reasons else "• No strong reversal drivers yet"
        warn_html = (
            f"<div style='color:#fbbf24;font-size:0.78rem;margin-top:6px;'>⚠ {' · '.join(r.option.safety_warnings)}</div>"
            if r.option.safety_warnings
            else ""
        )

        st.markdown(
            f"""
            <div class="{card_cls}">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div>
                        <strong style="font-size:1.15rem;color:#f8fafc;">{r.ticker}</strong>
                        <span style="color:#94a3b8;margin-left:6px;">${r.price:.2f}</span>
                    </div>
                    <div>{sig_badge}{gate_badge}<strong style="color:#f8fafc;">{r.total_score:.0f}/100</strong></div>
                </div>
                <div class="card-meta">
                    RSI (D/1H): <b>{r.daily_rsi:.1f} / {r.hourly_rsi:.1f}{hook}</b> &nbsp;|&nbsp;
                    Vol: <b>{r.vol_ratio_20:.2f}x</b> &nbsp;|&nbsp;
                    FINRA 5D: <b>{shadow_str}</b><br>
                    Call: <b>{r.option.summary_label()}</b>
                </div>
                <div class="card-drivers">
                    <div style="color:#94a3b8;font-size:0.72rem;text-transform:uppercase;margin-bottom:2px;">Signal Source</div>
                    {drivers_html}
                </div>
                {warn_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(f"Inspect {r.ticker} Chart", key=f"btn_{r.ticker}", use_container_width=True):
            st.session_state["selected_ticker"] = r.ticker
            st.toast(f"Loaded {r.ticker} — tap the 📊 Chart tab to view.")

    return results


# ---------------------------------------------------------------------------
# TAB 1: SIGNALS
# ---------------------------------------------------------------------------
with tab_signals:
    if not tickers:
        st.warning("Add at least one ticker in Improve & Alerts.")
        scan_results: list[ScanResult] = []
    else:
        manual_scan = st.button("🔄 Scan Watchlist Now", use_container_width=True, type="primary")
        if st.session_state["auto_refresh"]:
            @st.fragment(run_every=timedelta(minutes=15))
            def _auto_signals() -> None:
                _render_signals_tab(force_refresh=manual_scan)

            _auto_signals()
            scan_results = st.session_state.get("last_results", [])
        else:
            scan_results = _render_signals_tab(force_refresh=manual_scan)


# ---------------------------------------------------------------------------
# TAB 2: CHART & DEEP DIVE
# ---------------------------------------------------------------------------
with tab_chart:
    valid_results = [r for r in st.session_state.get("last_results", []) if not r.error]
    if not valid_results:
        st.info("Run a scan in the 🔥 Signals tab first.")
    else:
        ticker_names = [r.ticker for r in valid_results]
        default_idx = ticker_names.index(st.session_state["selected_ticker"]) if st.session_state["selected_ticker"] in ticker_names else 0
        chosen_ticker = st.selectbox("Select Ticker", options=ticker_names, index=default_idx)
        st.session_state["selected_ticker"] = chosen_ticker
        res = next(r for r in valid_results if r.ticker == chosen_ticker)

        st.plotly_chart(_build_ticker_chart(res), use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("RSI Score", f"{res.rsi_score:.1f}/{res.weights_used['rsi']:.0f}")
        c2.metric("Shadow Score", f"{res.shadow_score:.1f}/{res.weights_used['shadow']:.0f}")
        c3.metric("Opt/Trend", f"{res.options_trend_score:.1f}/{res.weights_used['options_trend']:.0f}")

        opt = res.option
        with st.expander("Contract & Safety Gate Details", expanded=True):
            if opt.contract_symbol != "N/A":
                st.write(f"**Contract:** `{opt.contract_symbol}` ({opt.dte} DTE)")
                st.write(f"**Strike / Delta:** `${opt.strike:g}C` · Δ `{opt.delta:.2f}`" if opt.delta else f"**Strike:** `${opt.strike:g}C`")
                st.write(f"**Bid / Ask / Spread:** `${opt.bid:.2f}` / `${opt.ask:.2f}` ({opt.spread_pct:.1f}%)" if opt.spread_pct is not None else f"**Last:** `${opt.last_price:.2f}`")
                st.write(f"**Open Interest:** `{opt.open_interest:,}` · **C/P Vol:** `{opt.call_put_vol_ratio:.2f}`" if opt.call_put_vol_ratio else f"**Open Interest:** `{opt.open_interest:,}`")
                iv_str = f"{opt.implied_volatility * 100:.1f}%" if opt.implied_volatility else "N/A"
                hv_str = f"{opt.hv_30 * 100:.1f}%" if opt.hv_30 else "N/A"
                st.write(f"**IV / 30D HV:** `{iv_str}` / `{hv_str}`")
                st.write(f"**Next Earnings:** `{opt.earnings_date or 'Not scheduled'}`")
            else:
                st.caption("Option chain skipped (pre-score below cutoff) or unavailable.")


# ---------------------------------------------------------------------------
# TAB 3: SCOREBOARD (True BUY vs False BUY Tracker)
# ---------------------------------------------------------------------------
with tab_scoreboard:
    st.subheader("🏆 BUY Signal Scoreboard")
    st.caption("Tracks every popped BUY signal over the next 15 trading days (+5% target before -5% stop = TRUE BUY).")

    if st.button("Refresh Scoreboard Prices", use_container_width=True):
        st.session_state.pop("scoreboard_cache", None)

    if "scoreboard_cache" not in st.session_state:
        with st.spinner("Checking forward results for logged BUY signals..."):
            st.session_state["scoreboard_cache"] = evaluate_scoreboard(SIGNAL_LOG_FILE)

    scored_df, stats = st.session_state["scoreboard_cache"]

    if scored_df.empty:
        st.info("No BUY signals logged yet. As soon as a ticker crosses your BUY threshold, it will be tracked here automatically.")
    else:
        s1, s2, s3 = st.columns(3)
        win_str = f"{stats['win_rate_pct']:.1f}%" if stats["win_rate_pct"] is not None else "—"
        s1.metric("Win Rate", win_str)
        s2.metric("TRUE / FALSE", f"{stats['true_buys']} / {stats['false_buys']}")
        s3.metric("Avg Max Gain", f"{stats['avg_mfe_pct']:+.1f}%")

        for _, row in scored_df.iloc[::-1].iterrows():
            v = row["verdict"]
            v_cls = "badge-true" if v == "TRUE BUY" else ("badge-false" if v == "FALSE BUY" else "badge-open")
            ret_color = "#4ade80" if row["current_return_pct"] >= 0 else "#f87171"
            r5 = f"{row['ret_5d_pct']:+.1f}%" if pd.notna(row["ret_5d_pct"]) else "—"
            r10 = f"{row['ret_10d_pct']:+.1f}%" if pd.notna(row["ret_10d_pct"]) else "—"

            st.markdown(
                f"""
                <div class="signal-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <strong style="font-size:1.05rem;color:#f8fafc;">{row['ticker']}</strong>
                            <span style="color:#94a3b8;font-size:0.82rem;margin-left:6px;">{row['date']}</span>
                        </div>
                        <div>
                            <span class="badge {v_cls}">{v}</span>
                            <strong style="color:{ret_color};">{row['current_return_pct']:+.1f}%</strong>
                        </div>
                    </div>
                    <div class="card-meta">
                        Entry <b>${row['entry_price']:.2f}</b> → Now <b>${row['current_price']:.2f}</b> ({int(row['days_elapsed'])}d) &nbsp;|&nbsp; Score <b>{row['score']:.0f}</b><br>
                        5D: <b>{r5}</b> &nbsp;|&nbsp; 10D: <b>{r10}</b> &nbsp;|&nbsp; Peak (MFE): <b>{row['mfe_pct']:+.1f}%</b> &nbsp;|&nbsp; Drawdown: <b>{row['mae_pct']:+.1f}%</b>
                    </div>
                    <div class="card-drivers">
                        <div style="color:#94a3b8;font-size:0.72rem;text-transform:uppercase;margin-bottom:2px;">Original Trigger Source</div>
                        {row['source_summary'] or 'Logged BUY signal'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if Path(SIGNAL_LOG_FILE).exists():
            st.download_button(
                "⬇️ Download signal_log.csv",
                data=Path(SIGNAL_LOG_FILE).read_bytes(),
                file_name="signal_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
