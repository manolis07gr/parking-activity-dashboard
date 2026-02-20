import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import os
from datetime import date, timedelta

# ────────────────────────────────────────────────
# CONFIG & FILE PATHS
# ────────────────────────────────────────────────
OVERALL_FILE = "overall_daily_metrics.csv"
DAILY_FILE = "daily_per_property_metrics.csv"
DAILY_VEH_CLASS_FILE = "daily_vehicle_class_metrics.csv"
DAILY_VEH_TYPE_FILE = "daily_vehicle_type_metrics.csv"
DAILY_VEH_MAKE_FILE = "daily_vehicle_make_metrics.csv"  # NEW
DUR_STATS_FILES = {
    "propertyType": "duration_stats_by_propertyType.csv",
    "geography": "duration_stats_by_geography.csv",
    "vehicleClass": "duration_stats_by_vehicleClass.csv",
    "vehicleType": "duration_stats_by_vehicleType.csv",
    "vehicleMake": "duration_stats_by_vehicleMake.csv"  # NEW
}

# ────────────────────────────────────────────────
# CACHED DATA LOADER
# ────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_data():
    if not os.path.exists(OVERALL_FILE) or not os.path.exists(DAILY_FILE):
        st.error("Required CSV files not found. Run the analytics script first.")
        st.stop()

    overall = pd.read_csv(OVERALL_FILE, parse_dates=['date'])
    daily = pd.read_csv(DAILY_FILE, parse_dates=['date_local'])
    veh_class = pd.read_csv(DAILY_VEH_CLASS_FILE, parse_dates=['date_local']) if os.path.exists(DAILY_VEH_CLASS_FILE) else pd.DataFrame()
    veh_type = pd.read_csv(DAILY_VEH_TYPE_FILE, parse_dates=['date_local']) if os.path.exists(DAILY_VEH_TYPE_FILE) else pd.DataFrame()
    veh_make = pd.read_csv(DAILY_VEH_MAKE_FILE, parse_dates=['date_local']) if os.path.exists(DAILY_VEH_MAKE_FILE) else pd.DataFrame()

    overall['date'] = pd.to_datetime(overall['date']).dt.date
    daily['date_local'] = pd.to_datetime(daily['date_local']).dt.date
    if not veh_class.empty:
        veh_class['date_local'] = pd.to_datetime(veh_class['date_local']).dt.date
    if not veh_type.empty:
        veh_type['date_local'] = pd.to_datetime(veh_type['date_local']).dt.date
    if not veh_make.empty:
        veh_make['date_local'] = pd.to_datetime(veh_make['date_local']).dt.date

    return overall, daily, veh_class, veh_type, veh_make

# ────────────────────────────────────────────────
# LOAD DATA
# ────────────────────────────────────────────────
overall, daily, veh_class, veh_type, veh_make = load_data()

# ────────────────────────────────────────────────
# GET UNIQUE FILTER VALUES
# ────────────────────────────────────────────────
prop_types = sorted(daily['propertyType'].dropna().unique()) if 'propertyType' in daily.columns else []
geos = sorted(daily['geography'].dropna().unique()) if 'geography' in daily.columns else []
veh_classes = sorted(veh_class['vehicleClass'].dropna().unique()) if not veh_class.empty and 'vehicleClass' in veh_class.columns else []
veh_types = sorted(veh_type['vehicleType'].dropna().unique()) if not veh_type.empty and 'vehicleType' in veh_type.columns else []
veh_makes = sorted(veh_make['vehicleMake'].dropna().unique()) if not veh_make.empty and 'vehicleMake' in veh_make.columns else []

# ────────────────────────────────────────────────
# SIDEBAR
# ────────────────────────────────────────────────
st.set_page_config(page_title="Parking Activity Dashboard", layout="wide")

st.title("Parking Activity Dashboard")
st.caption(f"Data from July 1, 2025 onward | Last refreshed: {date.today()}")

with st.sidebar:
    st.header("Filters")
    selected_prop_type = st.multiselect("Property Type", prop_types, default=prop_types)
    selected_geo = st.multiselect("Geography", geos, default=geos)
    selected_class = st.multiselect("Vehicle Class", veh_classes, default=veh_classes)
    selected_vtype = st.multiselect("Vehicle Type", veh_types, default=veh_types)
    selected_make = st.multiselect("Vehicle Make", veh_makes, default=veh_makes)

    st.header("Group By (for Comparison)")
    group_by = st.selectbox("Group lines by", ["None", "propertyType", "geography", "vehicleClass", "vehicleType", "vehicleMake"])

    st.header("Trend Overlays")
    show_7day = st.checkbox("Show 7-day rolling average", value=True)
    show_30day = st.checkbox("Show 30-day rolling average", value=True)

# ────────────────────────────────────────────────
# FILTER FUNCTION
# ────────────────────────────────────────────────
def get_filtered_data(df, prop_type, geo, vclass, vtype, vmake):
    f = df.copy()
    if prop_type and 'propertyType' in f.columns:
        f = f[f['propertyType'].isin(prop_type)]
    if geo and 'geography' in f.columns:
        f = f[f['geography'].isin(geo)]
    if vclass and 'vehicleClass' in f.columns:
        f = f[f['vehicleClass'].isin(vclass)]
    if vtype and 'vehicleType' in f.columns:
        f = f[f['vehicleType'].isin(vtype)]
    if vmake and 'vehicleMake' in f.columns:
        f = f[f['vehicleMake'].isin(vmake)]
    return f

# ────────────────────────────────────────────────
# AGGREGATION WITH GROUPING SUPPORT
# ────────────────────────────────────────────────
def aggregate_data(f_data, group_by_dim):
    group_cols = ['date_local']
    color_col = None

    if group_by_dim != "None" and group_by_dim in f_data.columns:
        group_cols.append(group_by_dim)
        color_col = group_by_dim

    if f_data.empty:
        return pd.DataFrame(), None

    agg = f_data.groupby(group_cols, as_index=False).apply(
        lambda g: pd.Series({
            'session_count_sum': g['session_count'].sum(),
            'totalSpaces_sum': g['totalSpaces'].sum(),
            'turnover': (g['session_count'] * g['totalSpaces']).sum() / g['totalSpaces'].sum()
                        if g['totalSpaces'].sum() > 0 else np.nan,
            'pai': ((g['session_count'] * g['totalSpaces']).sum() / g['totalSpaces'].sum()) * 100
                   if g['totalSpaces'].sum() > 0 else np.nan
        }),
        include_groups=False
    )

    agg['date_local'] = pd.to_datetime(agg['date_local']).dt.date
    return agg, color_col

# ────────────────────────────────────────────────
# SELECT DATA SOURCE BASED ON GROUP_BY
# ────────────────────────────────────────────────
source_df = daily
if group_by == "vehicleClass" and not veh_class.empty:
    source_df = veh_class
elif group_by == "vehicleType" and not veh_type.empty:
    source_df = veh_type
elif group_by == "vehicleMake" and not veh_make.empty:
    source_df = veh_make

filtered_source = get_filtered_data(source_df, selected_prop_type, selected_geo, selected_class, selected_vtype, selected_make)

agg_turn, color_turn = aggregate_data(filtered_source, group_by)
agg_pai, color_pai = aggregate_data(filtered_source, group_by)

# ────────────────────────────────────────────────
# TABS
# ────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Turnover Rate",
    "Parking Activity Index (PAI)",
    "Duration Distributions",
    "Macro Insights",
    "Automaker Trends"  # NEW
])

# ── Rolling Helper ──────────────────────────────────────────────────────
def add_rolling(fig, df, y_col, show7, show30, color_col=None):
    x_col = 'date_local'
    if color_col and color_col in df.columns:
        color_map = {trace.name: trace.line.color for trace in fig.data if trace.name}

        for c in df[color_col].unique():
            sub = df[df[color_col] == c].sort_values(x_col)
            if sub.empty or sub[y_col].isna().all():
                continue
            color = color_map.get(str(c), 'gray')
            if show7:
                sub['roll7'] = sub[y_col].rolling(7, min_periods=3).mean()
                fig.add_scatter(x=sub[x_col], y=sub['roll7'], mode='lines',
                                line=dict(dash='dash', color=color),
                                name=f'{c} 7-day roll')
            if show30:
                sub['roll30'] = sub[y_col].rolling(30, min_periods=7).mean()
                fig.add_scatter(x=sub[x_col], y=sub['roll30'], mode='lines',
                                line=dict(dash='dot', color=color),
                                name=f'{c} 30-day roll')
    else:
        if show7:
            df['roll7'] = df[y_col].rolling(7, min_periods=3).mean()
            fig.add_scatter(x=df[x_col], y=df['roll7'], mode='lines',
                            line=dict(dash='dash', color='orange'), name='7-day rolling')
        if show30:
            df['roll30'] = df[y_col].rolling(30, min_periods=7).mean()
            fig.add_scatter(x=df[x_col], y=df['roll30'], mode='lines',
                            line=dict(dash='dot', color='purple'), name='30-day rolling')

# ── Tab 1: Turnover ─────────────────────────────────────────────────────
with tab1:
    st.subheader("Daily Weighted Turnover Rate")
    if agg_turn.empty:
        st.warning("No data matches current filters.")
    else:
        fig_turn = px.line(agg_turn, x='date_local', y='turnover', color=color_turn,
                           title="Weighted Daily Turnover Rate")
        add_rolling(fig_turn, agg_turn, 'turnover', show_7day, show_30day, color_turn)
        st.plotly_chart(fig_turn, use_container_width=True)

# ── Tab 2: PAI ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("Parking Activity Index (PAI = Turnover × 100)")
    if agg_pai.empty:
        st.warning("No data matches current filters.")
    else:
        fig_pai = px.line(agg_pai, x='date_local', y='pai', color=color_pai,
                          title="Weighted Parking Activity Index")
        add_rolling(fig_pai, agg_pai, 'pai', show_7day, show_30day, color_pai)
        st.plotly_chart(fig_pai, use_container_width=True)

# ── Tab 3: Duration ─────────────────────────────────────────────────────
with tab3:
    st.subheader("Parking Duration Statistics")
    dur_data = {}
    for k, f in DUR_STATS_FILES.items():
        if os.path.exists(f):
            try:
                dur_data[k] = pd.read_csv(f, index_col=0)
            except:
                pass

    if not dur_data:
        st.warning("No duration stats files found.")
    else:
        selected_dim = st.selectbox("Show stats by", list(dur_data.keys()), index=0)

        if selected_dim in dur_data:
            stats = dur_data[selected_dim]
            st.dataframe(
                stats.style.format({
                    'avg_h': '{:.1f}', 'median_h': '{:.1f}', 'std_h': '{:.1f}',
                    'p75_h': '{:.1f}', 'p90_h': '{:.1f}', 'pct_long_stay_%': '{:.1f}%'
                })
            )

            fig_dur = px.bar(stats.reset_index(), x=stats.index.name, y='avg_h',
                             title=f"Average Duration by {selected_dim}")
            st.plotly_chart(fig_dur, use_container_width=True)

# ── Tab 4: Macro Insights ───────────────────────────────────────────────
with tab4:
    st.subheader("Macroeconomic Trend Insights – Parking Signals")

    colA, colB = st.columns([3, 2])

    with colA:
        if overall.empty:
            st.warning("No overall data available.")
        else:
            latest = overall.iloc[-1]
            prev_30_start = latest['date'] - timedelta(days=30)
            prev_30 = overall[overall['date'] >= prev_30_start]

            pai_latest = latest.get('pai', np.nan)
            pai_trend = prev_30['pai'].pct_change().mean() * 100 if len(prev_30) > 1 and 'pai' in prev_30 else 0

            trend_text = "rising" if pai_trend > 0.5 else "declining" if pai_trend < -0.5 else "stable"

            st.markdown(f"""
            **Latest PAI** (as of {latest['date']}): **{pai_latest:.1f}**
            **30-day trend**: **{trend_text.capitalize()}** ({pai_trend:+.1f}% change)
            **Coverage reliability**: {latest.get('coverage', 0)*100:.0f}%
            """)

            st.markdown("### Key Observations")
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("""
                **Mobility & Demand Signals**
                - Overall activity remains moderately elevated vs Q3 2025 baseline.
                - Airports show strongest long-stay behavior (proxy for sustained travel demand).
                """)

            with col2:
                st.markdown("""
                **Vehicle Segment Clues**
                - Luxury vehicles maintain higher average durations → resilient high-net-worth travel.
                - EV share gradually increasing but still minor → early adoption phase.
                """)

            st.markdown("### Watch For")
            st.markdown("""
            - Acceleration in short-stay corporate parking → potential office-return slowdown.
            - Regional divergence (East vs West) → geographic economic decoupling.
            - Sudden coverage drops → upstream data quality signal.
            """)

    with colB:
        st.markdown("### Automaker Macro Trends – Parking Signals")

        if veh_make.empty:
            st.warning("No vehicle make data available.")
        else:
            # Use last 60 days for trend (or adjust)
            trend_start = max(veh_make['date_local'].min(), latest['date'] - timedelta(days=60))
            recent_make = veh_make[veh_make['date_local'] >= trend_start]

            if recent_make.empty:
                st.info("Not enough recent data for automaker trends.")
            else:
                # Current period share
                curr_share = recent_make.groupby('vehicleMake')['session_count'].sum().reset_index()
                curr_share['share_pct'] = curr_share['session_count'] / curr_share['session_count'].sum() * 100

                # Previous period (e.g. prior 30 days)
                prev_start = recent_make['date_local'].max() - timedelta(days=60)
                prev_make = recent_make[recent_make['date_local'] < recent_make['date_local'].max() - timedelta(days=30)]

                if not prev_make.empty:
                    prev_share = prev_make.groupby('vehicleMake')['session_count'].sum().reset_index()
                    prev_share['prev_share_pct'] = prev_share['session_count'] / prev_share['session_count'].sum() * 100

                    merged = curr_share.merge(prev_share[['vehicleMake', 'prev_share_pct']], on='vehicleMake', how='left')
                    merged['change_pp'] = merged['share_pct'] - merged['prev_share_pct'].fillna(0)
                    merged['trend'] = merged['change_pp'].apply(
                        lambda x: '↑ Rising' if x > 0.5 else '↓ Falling' if x < -0.5 else 'Stable'
                    )

                    # Sort by current share descending
                    merged = merged.sort_values('share_pct', ascending=False).head(10)

                    st.dataframe(
                        merged[['vehicleMake', 'share_pct', 'change_pp', 'trend']].style.format({
                            'share_pct': '{:.1f}%',
                            'change_pp': '{:+.1f} pp',
                        }).applymap(
                            lambda v: 'color: green' if isinstance(v, str) and 'Rising' in v else
                                      'color: red' if isinstance(v, str) and 'Falling' in v else '',
                            subset=['trend']
                        ),
                        hide_index=True
                    )

                    # Simple interpretation
                    top_rising = merged[merged['change_pp'] > 1].sort_values('change_pp', ascending=False).head(3)
                    top_falling = merged[merged['change_pp'] < -1].sort_values('change_pp').head(3)

                    insight = ""
                    if not top_rising.empty:
                        insight += f"- **Rising brands**: {', '.join(top_rising['vehicleMake'])} (gaining share → possible consumer preference shift)\n"
                    if not top_falling.empty:
                        insight += f"- **Falling brands**: {', '.join(top_falling['vehicleMake'])} (losing share → watch for pricing/competition pressure)\n"
                    if 'Tesla' in merged['vehicleMake'].values:
                        tesla_change = merged[merged['vehicleMake'] == 'Tesla']['change_pp'].iloc[0]
                        insight += f"- **Tesla trend**: {'gaining' if tesla_change > 0 else 'losing'} {abs(tesla_change):.1f} pp → EV market signal\n"

                    if insight:
                        st.markdown("**Macro Read**:\n" + insight)
                    else:
                        st.markdown("**Macro Read**: No strong directional moves in top brands yet.")
# ── Tab 5: Automaker Trends ─────────────────────────────────────────────
with tab5:
    st.subheader("Automaker Trends – Share by Parking Events")

    if veh_make.empty:
        st.warning("No vehicle make data available.")
    else:
        # Date range selector
        min_d = veh_make['date_local'].min()
        max_d = veh_make['date_local'].max()
        default_start = max(min_d, max_d - timedelta(days=90))  # last 90 days default
        selected_period = st.date_input(
            "Select period for share calculation",
            (default_start, max_d),
            min_value=min_d,
            max_value=max_d
        )

        # New: Group by options for pie chart
        group_option = st.radio(
            "Group share calculation by",
            ["Overall (all data)", "Property Type", "Geography", "Property Type + Geography"],
            horizontal=True,
            index=0
        )

        # Filter period
        f_make = veh_make[
            (veh_make['date_local'] >= selected_period[0]) &
            (veh_make['date_local'] <= selected_period[1])
        ]

        # Apply global filters (vehicle class/type/make)
        f_make = get_filtered_data(f_make, selected_prop_type, selected_geo, selected_class, selected_vtype, selected_make)

        if f_make.empty:
            st.warning("No data matches current filters/period.")
        else:
            # Determine grouping column(s)
            group_cols = []
            title_suffix = ""

            if group_option == "Property Type":
                group_cols = ['propertyType']
                title_suffix = "by Property Type"
            elif group_option == "Geography":
                group_cols = ['geography']
                title_suffix = "by Geography"
            elif group_option == "Property Type + Geography":
                group_cols = ['propertyType', 'geography']
                title_suffix = "by Property Type & Geography"
            # else: overall (no extra group)

            # Aggregate shares
            if group_cols:
                # Grouped pie (one pie per group value)
                grouped = f_make.groupby(group_cols + ['vehicleMake'])['session_count'].sum().reset_index()
                grouped['share_pct'] = grouped.groupby(group_cols)['session_count'].transform(
                    lambda x: x / x.sum() * 100 if x.sum() > 0 else 0
                )

                # Create multi-pie layout
                unique_groups = grouped[group_cols[0]].unique() if group_cols else []
                if len(unique_groups) > 6:
                    st.info("Many groups — showing top categories only.")
                    unique_groups = grouped.groupby(group_cols[0])['session_count'].sum().nlargest(6).index

                cols = st.columns(min(3, len(unique_groups)))
                for i, g_val in enumerate(unique_groups):
                    sub = grouped[grouped[group_cols[0]] == g_val]
                    if len(group_cols) > 1:
                        # For combined, show compound label
                        g_label = f"{g_val} + {grouped[group_cols[1]].iloc[0]}"  # simplistic
                    else:
                        g_label = str(g_val)

                    fig_pie = px.pie(
                        sub.sort_values('share_pct', ascending=False).head(10),
                        values='share_pct',
                        names='vehicleMake',
                        title=f"{g_label} ({sub['session_count'].sum():,} events)",
                        hole=0.3
                    )
                    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                    cols[i % len(cols)].plotly_chart(fig_pie, use_container_width=True)

            else:
                # Overall single pie
                make_share = f_make.groupby('vehicleMake')['session_count'].sum().reset_index()
                make_share['share_pct'] = make_share['session_count'] / make_share['session_count'].sum() * 100

                fig_share = px.pie(
                    make_share.sort_values('share_pct', ascending=False).head(15),
                    values='share_pct',
                    names='vehicleMake',
                    title="Overall Share by Vehicle Make",
                    hole=0.3
                )
                fig_share.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig_share, use_container_width=True)

            # Automaker Macro Summary (always overall for simplicity)
            st.markdown("### Automaker Macro Trends")
            if 'vehicleMake' in f_make.columns:
                curr_share = f_make.groupby('vehicleMake')['session_count'].sum().reset_index()
                curr_share['share_pct'] = curr_share['session_count'] / curr_share['session_count'].sum() * 100

                # MoM change (previous 30 days)
                prev_start = f_make['date_local'].max() - timedelta(days=60)
                prev_make = f_make[f_make['date_local'] < f_make['date_local'].max() - timedelta(days=30)]
                if not prev_make.empty:
                    prev_share = prev_make.groupby('vehicleMake')['session_count'].sum().reset_index()
                    prev_share['prev_share_pct'] = prev_share['session_count'] / prev_share['session_count'].sum() * 100

                    merged = curr_share.merge(prev_share[['vehicleMake', 'prev_share_pct']], on='vehicleMake', how='left')
                    merged['change_pp'] = merged['share_pct'] - merged['prev_share_pct'].fillna(0)
                    merged['trend'] = merged['change_pp'].apply(
                        lambda x: '↑ Rising' if x > 0.5 else '↓ Falling' if x < -0.5 else 'Stable'
                    )

                    top_rising = merged.nlargest(3, 'change_pp')[['vehicleMake', 'change_pp', 'trend']]
                    top_falling = merged.nsmallest(3, 'change_pp')[['vehicleMake', 'change_pp', 'trend']]

                    if not top_rising.empty:
                        st.markdown(f"**Rising brands**: {', '.join([f'{r.vehicleMake} ({r.change_pp:+.1f} pp)' for _, r in top_rising.iterrows()])}")
                    if not top_falling.empty:
                        st.markdown(f"**Falling brands**: {', '.join([f'{r.vehicleMake} ({r.change_pp:+.1f} pp)' for _, r in top_falling.iterrows()])}")

                    # Tesla special callout
                    if 'Tesla' in merged['vehicleMake'].values:
                        tesla_ch = merged[merged['vehicleMake'] == 'Tesla']['change_pp'].iloc[0]
                        st.markdown(f"- **Tesla**: {'gaining' if tesla_ch > 0 else 'losing'} {abs(tesla_ch):.1f} pp → EV market momentum")

# ────────────────────────────────────────────────
# REFRESH BUTTON
# ────────────────────────────────────────────────
if st.button("↻ Refresh Data (Check for New CSVs)"):
    st.cache_data.clear()
    st.rerun()
