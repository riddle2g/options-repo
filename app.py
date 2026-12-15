"""
Mobile-first Streamlit dashboard for the live options swing-trading BUY scanner.
Optimized for Android WebView (Nord N30): hides Streamlit chrome, fits 4 tabs on
one row, caches scans for 15 min, and shows a live progress bar during scans.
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

# Clean native-app CSS: hides Streamlit top/bottom chrome and fixes mobile spacing
st.markdown(
    """
    <style>
    header[data-testid="stHeader"],
    #MainMenu,
    footer,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="manage-app-button"] {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }
    .stApp {
        background-color: #0b0f17;
    }
    .block-container {
        padding-top: 0.75rem !important;
        padding-bottom: 2rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        max-width: 700px !important;
    }
    button[data-baseweb="tab"] {
        padding: 8px 10px !important;
        font-size: 0.86rem !important;
    }
    .app-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.02em;
    }
    .signal-card {
        background: #131a26;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 13px 14px;
        margin-bottom: 10px;
    }
    .signal-card-buy { border-left: 4px solid #22c55e; }
    .signal-card-watch { border-left: 4px solid #475569; }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-right: 5px;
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
        font-size: 0.82rem;
        margin-top: 6px;
        line-height: 1.45;
    }
    .card-drivers {
        background: #0b1120;
        border-radius: 8px;
        padding: 8px 10px;
        margin-top: 8px;
        font-size: 0.80rem;
        color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _parse_watchlist(raw: str) -> list[str]:
    tokens = raw.replace("\n", ",").replace(" ", ",").split(",")
    return list(dict.fromkeys(t.strip().upper() for t in tokens if t.strip()))


@st.cache_data(ttl=900, show_spinner=False)
def _cached_scan(tickers_tuple: tuple[str, ...], weights_tuple: tuple[tuple[str, float], ...]) -> tuple[list[ScanResult], str]:
    weights_dict = dict(weights_tuple)
    results = scan_watchlist(list(tickers_tuple), weights=weights_dict)
    return results, datetime.now().strftime("%I:%M %p")


def _build_ticker_chart(res: ScanResult) -> go.Figure:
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
        height=640,
        margin=dict(l=6, r=6, t=36, b=14),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#131a26",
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
) -> tuple[list[ScanResult], str]:
    tickers_tuple = tuple(tickers)
    weights_tuple = tuple(sorted(weights.items()))

    if force_refresh:
        _cached_scan.clear()
        bar = st.progress(0, text="Fetching FINRA short volume & starting live scan...")

        def _on_prog(done: int, total: int, sym: str) -> None:
            bar.progress(done / max(total, 1), text=f"Scanned {sym} ({done}/{total})...")

        results = scan_watchlist(list(tickers_tuple), weights=weights, progress_cb=_on_prog)
        bar.empty()
        scan_time = datetime.now().strftime("%I:%M %p")
        st.session_state["last_results"] = results
        st.session_state["last_scan_time"] = scan_time
    else:
        with st.status("Loading live scanner data...", expanded=False) as status:
            results, scan_time = _cached_scan(tickers_tuple, weights_tuple)
            status.update(label=f"Scan ready ({scan_time})", state="complete")
        st.session_state["last_results"] = results
        st.session_state["last_scan_time"] = scan_time

    logged = log_signals_to_csv(results, threshold=threshold, csv_path=SIGNAL_LOG_FILE)
    if logged > 0:
        st.toast(f"Logged {logged} new BUY signal(s)")

    if enable_alerts:
        sent = 0
        for r in results:
            if not r.error and r.total_score >= threshold:
                if ntfy_topic.strip() and send_ntfy_alert(ntfy_topic, r):
                    sent += 1
                if discord_webhook.strip() and send_discord_alert(discord_webhook, r):
                    sent += 1
        if sent > 0:
            st.toast(f"Sent {sent} BUY push alert(s)")

    return results, scan_time


# Session defaults
for k, v in {
    "watchlist_text": ", ".join(DEFAULT_WATCHLIST),
    "score_threshold": 75,
    "auto_refresh": False,
    "only_buy": False,
    "ntfy_topic": "",
    "discord_webhook": "",
    "enable_alerts": True,
    "selected_ticker": DEFAULT_WATCHLIST[0],
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

w_state = load_weights()
active_weights = w_state["weights"]

st.markdown('<div class="app-title">📈 Swing Options Scanner</div>', unsafe_allow_html=True)

tab_signals, tab_chart, tab_scoreboard, tab_improve = st.tabs(
    ["🔥 Signals", "📊 Chart", "🏆 Score", "⚙️ Tune"]
)

# ---------------------------------------------------------------------------
# TAB 4: TUNE & ALERTS
# ---------------------------------------------------------------------------
with tab_improve:
    st.subheader("🧠 Self-Improving Weights")
    st.caption(
        f"Active: **RSI {active_weights['rsi']:.0f}** · "
        f"**Shadow {active_weights['shadow']:.0f}** · "
        f"**Opt/Trend {active_weights['options_trend']:.0f}**"
    )

    if st.button("Analyze Scoreboard & Tune Weights", use_container_width=True):
        with st.spinner("Evaluating BUY outcomes..."):
            sb_df, sb_stats = evaluate_scoreboard()
            tune = compute_self_tuned_weights(sb_df, active_weights)
        st.session_state["last_tune"] = (tune, sb_stats)

    if "last_tune" in st.session_state:
        tune, sb_stats = st.session_state["last_tune"]
        if tune["ready"]:
            rec = tune["recommended"]
            st.success(tune["reason"])
            st.write(
                f"Recommended: **RSI {rec['rsi']:.1f}** · "
                f"**Shadow {rec['shadow']:.1f}** · "
                f"**Opt/Trend {rec['options_trend']:.1f}**"
            )
            if st.button("✅ Apply Self-Tuned Weights", use_container_width=True, type="primary"):
                save_weights(rec, auto_tune=w_state["auto_tune"], note="user_applied_tune", win_rate=sb_stats["win_rate_pct"])
                _cached_scan.clear()
                st.rerun()
        else:
            st.info(tune["reason"])

    col_auto, col_reset = st.columns(2)
    with col_auto:
        auto_tune_toggle = st.toggle("Auto-tune", value=bool(w_state.get("auto_tune", False)))
        if auto_tune_toggle != bool(w_state.get("auto_tune", False)):
            save_weights(active_weights, auto_tune=auto_tune_toggle, note="toggle_auto_tune")
            st.rerun()
    with col_reset:
        if st.button("Reset 40/40/20", use_container_width=True):
            save_weights(DEFAULT_WEIGHTS, auto_tune=False, note="reset_default")
            _cached_scan.clear()
            st.rerun()

    st.divider()
    st.subheader("🔔 Phone Push Alerts (ntfy.sh)")
    st.session_state["ntfy_topic"] = st.text_input(
        "ntfy.sh Topic",
        value=st.session_state["ntfy_topic"],
        placeholder="e.g. my-swing-alerts-9482",
    )
    if st.button("📲 Send Test Push", use_container_width=True):
        if send_test_ntfy(st.session_state["ntfy_topic"]):
            st.success("Test push sent! Check your notifications.")
        else:
            st.error("Enter a valid topic name first.")

    st.session_state["discord_webhook"] = st.text_input(
        "Discord Webhook (optional)",
        value=st.session_state["discord_webhook"],
        type="password",
    )
    st.session_state["enable_alerts"] = st.checkbox(
        "Auto-notify on BUY pop (1x/day)",
        value=st.session_state["enable_alerts"],
    )

    st.divider()
    st.subheader("⚙️ Scanner Settings")
    st.session_state["score_threshold"] = st.slider(
        "BUY Score Threshold", 0, 100, st.session_state["score_threshold"], 1
    )
    st.session_state["auto_refresh"] = st.toggle(
        "Auto-refresh every 15 min", value=st.session_state["auto_refresh"]
    )
    st.session_state["watchlist_text"] = st.text_area(
        "Watchlist", value=st.session_state["watchlist_text"], height=90
    )

tickers = _parse_watchlist(st.session_state["watchlist_text"])


def _render_signals_tab(force_refresh: bool) -> None:
    results, scan_time = _run_or_get_scan(
        tickers=tickers,
        threshold=st.session_state["score_threshold"],
        weights=active_weights,
        ntfy_topic=st.session_state["ntfy_topic"],
        discord_webhook=st.session_state["discord_webhook"],
        enable_alerts=st.session_state["enable_alerts"],
        force_refresh=force_refresh,
    )

    threshold = st.session_state["score_threshold"]
    triggered = [r for r in results if not r.error and r.total_score >= threshold]
    passing = [r for r in triggered if r.option.safety_status == "Pass"]

    m1, m2, m3 = st.columns(3)
    m1.metric("BUY Pops", len(triggered))
    m2.metric("Gate Pass", len(passing))
    m3.metric("Updated", scan_time)

    st.session_state["only_buy"] = st.toggle("BUY signals only", value=st.session_state["only_buy"])
    shown = triggered if st.session_state["only_buy"] else results

    if not shown:
        st.info("No tickers above your BUY threshold yet. Lower the threshold in ⚙️ Tune or toggle off 'BUY signals only'.")
        return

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
        drivers_html = "<br>".join(f"• {d}" for d in r.source_reasons) if r.source_reasons else "• Waiting for reversal confluence"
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
                        <strong style="font-size:1.12rem;color:#f8fafc;">{r.ticker}</strong>
                        <span style="color:#94a3b8;margin-left:6px;">${r.price:.2f}</span>
                    </div>
                    <div>{sig_badge}{gate_badge}<strong style="color:#f8fafc;">{r.total_score:.0f}/100</strong></div>
                </div>
                <div class="card-meta">
                    RSI: <b>{r.daily_rsi:.1f} / {r.hourly_rsi:.1f}{hook}</b> &nbsp;|&nbsp;
                    Vol: <b>{r.vol_ratio_20:.2f}x</b> &nbsp;|&nbsp;
                    FINRA: <b>{shadow_str}</b><br>
                    Call: <b>{r.option.summary_label()}</b>
                </div>
                <div class="card-drivers">
                    <div style="color:#94a3b8;font-size:0.70rem;text-transform:uppercase;margin-bottom:2px;">Signal Source</div>
                    {drivers_html}
                </div>
                {warn_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(f"📊 Open {r.ticker} Chart", key=f"btn_{r.ticker}", use_container_width=True):
            st.session_state["selected_ticker"] = r.ticker
            st.toast(f"Selected {r.ticker} — tap the 📊 Chart tab.")


# ---------------------------------------------------------------------------
# TAB 1: SIGNALS
# ---------------------------------------------------------------------------
with tab_signals:
    if not tickers:
        st.warning("Add at least one ticker in ⚙️ Tune.")
    else:
        manual_scan = st.button("🔄 Refresh Live Scan", use_container_width=True, type="primary")
        if st.session_state["auto_refresh"]:
            @st.fragment(run_every=timedelta(minutes=15))
            def _auto_signals() -> None:
                _render_signals_tab(force_refresh=manual_scan)

            _auto_signals()
        else:
            _render_signals_tab(force_refresh=manual_scan)


# ---------------------------------------------------------------------------
# TAB 2: CHART
# ---------------------------------------------------------------------------
with tab_chart:
    valid_results = [r for r in st.session_state.get("last_results", []) if not r.error]
    if not valid_results:
        st.info("Waiting for scan in 🔥 Signals.")
    else:
        ticker_names = [r.ticker for r in valid_results]
        default_idx = ticker_names.index(st.session_state["selected_ticker"]) if st.session_state["selected_ticker"] in ticker_names else 0
        chosen_ticker = st.selectbox("Ticker", options=ticker_names, index=default_idx)
        st.session_state["selected_ticker"] = chosen_ticker
        res = next(r for r in valid_results if r.ticker == chosen_ticker)

        st.plotly_chart(_build_ticker_chart(res), use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("RSI", f"{res.rsi_score:.0f}/{res.weights_used['rsi']:.0f}")
        c2.metric("Shadow", f"{res.shadow_score:.0f}/{res.weights_used['shadow']:.0f}")
        c3.metric("Opt/Trend", f"{res.options_trend_score:.0f}/{res.weights_used['options_trend']:.0f}")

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
# TAB 3: SCOREBOARD
# ---------------------------------------------------------------------------
with tab_scoreboard:
    st.subheader("🏆 BUY Scoreboard")
    st.caption("+5% before -5% within 15 trading days = TRUE BUY.")

    if st.button("Refresh Scoreboard", use_container_width=True):
        st.session_state.pop("scoreboard_cache", None)

    if "scoreboard_cache" not in st.session_state:
        with st.spinner("Evaluating forward results..."):
            st.session_state["scoreboard_cache"] = evaluate_scoreboard(SIGNAL_LOG_FILE)

    scored_df, stats = st.session_state["scoreboard_cache"]

    if scored_df.empty:
        st.info("No BUY signals logged yet. Triggered signals will track here automatically.")
    else:
        s1, s2, s3 = st.columns(3)
        win_str = f"{stats['win_rate_pct']:.1f}%" if stats["win_rate_pct"] is not None else "—"
        s1.metric("Win Rate", win_str)
        s2.metric("TRUE / FALSE", f"{stats['true_buys']} / {stats['false_buys']}")
        s3.metric("Avg Peak", f"{stats['avg_mfe_pct']:+.1f}%")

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
                            <span style="color:#94a3b8;font-size:0.80rem;margin-left:6px;">{row['date']}</span>
                        </div>
                        <div>
                            <span class="badge {v_cls}">{v}</span>
                            <strong style="color:{ret_color};">{row['current_return_pct']:+.1f}%</strong>
                        </div>
                    </div>
                    <div class="card-meta">
                        Entry <b>${row['entry_price']:.2f}</b> → Now <b>${row['current_price']:.2f}</b> ({int(row['days_elapsed'])}d)<br>
                        5D: <b>{r5}</b> &nbsp;|&nbsp; 10D: <b>{r10}</b> &nbsp;|&nbsp; Peak: <b>{row['mfe_pct']:+.1f}%</b> &nbsp;|&nbsp; Low: <b>{row['mae_pct']:+.1f}%</b>
                    </div>
                    <div class="card-drivers">
                        <div style="color:#94a3b8;font-size:0.70rem;text-transform:uppercase;margin-bottom:2px;">Trigger Source</div>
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
