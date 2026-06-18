#!/usr/bin/env python3
"""
plscl.py — PLS-SEM Analysis Tool
Usage: python plscl.py [data.csv model.py] [--bootstrap N] [--out DIR] [--title NAME]
       Defaults: input/data.csv  input/model.py  --bootstrap 1000  --out output
                 --title defaults to the current time as HH:MM (run name shown
                 at the top of index.html, e.g. "14:32"; pass --title to override,
                 e.g. --title "synthetic run")

Model definition can be a Python module exposing a `MODEL` dict (preferred,
see input/model.py) or a legacy model.txt mini-DSL file (see parse_model()).
"""

import sys, os, re, argparse, json, subprocess, importlib.util
from datetime import datetime
import numpy as np
import pandas as pd
import scipy.stats as stats
import pingouin as pg
from collections import defaultdict
from plspm.plspm import Plspm
import plspm.config as conf
from plspm.scheme import Scheme
from plspm.mode import Mode

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV   = os.path.join('input', 'data.csv')
DEFAULT_MODEL = os.path.join('input', 'model.py')
DEFAULT_OUT   = 'output'


# ── Model Parser ──────────────────────────────────────────────────────────────

def parse_model(path):
    """
    Parse model definition .txt file.

    Sections:
      [labels]           LV = Display Name
      [indicator_labels] indicator_prefix = Display Name
      [outer]            LV: ind1, ind2, ...
      [inner]            H1: LV1 -> LV2
      [indirect]         H6: LV1 -> LV2 -> LV3
    """
    model = {
        'labels': {},
        'indicator_labels': {},
        'outer': {},
        'inner': [],
        'indirect': [],
    }
    section = None
    for raw in open(path):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        m = re.match(r'^\[(\w+)\]$', line)
        if m:
            section = m.group(1).lower()
            continue
        if section == 'labels':
            m = re.match(r'^(\w+)\s*=\s*(.+)$', line)
            if m:
                model['labels'][m.group(1)] = m.group(2).strip()
        elif section == 'indicator_labels':
            m = re.match(r'^(\w+)\s*=\s*(.+)$', line)
            if m:
                model['indicator_labels'][m.group(1).upper()] = m.group(2).strip()
        elif section == 'outer':
            m = re.match(r'^(\w+)\s*:\s*(.+)$', line)
            if m:
                model['outer'][m.group(1)] = [x.strip() for x in m.group(2).split(',')]
        elif section == 'inner':
            m = re.match(r'^(?:(H\w+)\s*:\s*)?(\w+)\s*->\s*(\w+)$', line)
            if m:
                model['inner'].append((m.group(1) or '', m.group(2), m.group(3)))
        elif section == 'indirect':
            m = re.match(r'^(?:(H\w+)\s*:\s*)?(.+->.+)$', line)
            if m:
                hyp = m.group(1) or ''
                path_nodes = [x.strip() for x in m.group(2).split('->')]
                model['indirect'].append((hyp, path_nodes))
    return model


def load_model(path):
    """
    Load a model definition from either:
      - a .py module exposing a `MODEL` dict (preferred — see input/model.py),
        imported directly so it can be edited/validated like any Python code, or
      - a legacy .txt file in the [labels]/[outer]/[inner]/... mini-DSL,
        parsed by parse_model().

    Either way, returns a dict shaped like:
      {'labels': {...}, 'indicator_labels': {...}, 'outer': {...},
       'inner': [(hyp, from, to), ...], 'indirect': [(hyp, [lv, lv, lv]), ...]}
    """
    if path.endswith('.py'):
        spec = importlib.util.spec_from_file_location('plscl_model', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.MODEL
    return parse_model(path)


# ── Data Preparation ──────────────────────────────────────────────────────────

def prepare_data(df_raw, model):
    """Uppercase columns and compute averaged indicator columns (AvX11, etc.)."""
    df = df_raw.copy()
    df.columns = df.columns.str.upper()
    # Drop any pre-existing Av* columns to avoid duplicates when input already has them
    av_existing = [c for c in df.columns if c.startswith('AV')]
    df = df.drop(columns=av_existing)
    for lv, indicators in model['outer'].items():
        for ind in indicators:
            ind_u = ind.upper()
            cols = [c for c in df.columns if c.startswith(ind_u)]
            if cols:
                df[f'Av{ind_u}'] = df[cols].mean(axis=1).round(2)
            else:
                print(f'  WARNING: no raw columns for indicator prefix "{ind_u}"')
    return df


def get_item_groups(df, model):
    """
    Build mappings of item columns for each indicator and each LV.
    Returns dict: group_code -> list of column names in df.
    e.g. {'X11': ['X111','X112','X113'], 'X1': ['X111','X112','X113','X121',...], ...}
    """
    groups = {}
    df_upper = df.copy()
    df_upper.columns = df_upper.columns.str.upper()

    for lv, indicators in model['outer'].items():
        lv_cols = []
        for ind in indicators:
            ind_u = ind.upper()
            ind_cols = [c for c in df_upper.columns
                        if c.startswith(ind_u) and not c.startswith('AV')]
            groups[ind_u] = ind_cols
            lv_cols.extend(ind_cols)
        groups[lv] = lv_cols

    return groups


# ── PLSPM Config ──────────────────────────────────────────────────────────────

def _make_structure(model):
    paths_by_source = defaultdict(list)
    for _, frm, to in model['inner']:
        paths_by_source[frm].append(to)
    s = conf.Structure()
    for frm, tos in paths_by_source.items():
        s.add_path([frm], tos)
    return s


def build_configs(model, df):
    """Build averaged and item-level outer configs."""
    outer_avg = conf.Config(_make_structure(model).path(), scaled=False)
    for lv in model['outer']:
        outer_avg.add_lv_with_columns_named(lv, Mode.A, df, f'Av{lv}')

    outer_items = conf.Config(_make_structure(model).path(), scaled=False)
    for lv in model['outer']:
        outer_items.add_lv_with_columns_named(lv, Mode.A, df, lv)

    return outer_avg, outer_items


# ── Analysis ──────────────────────────────────────────────────────────────────

def run_analysis(df, outer_avg, outer_items, bootstrap_n):
    print('  Running main PLSPM model...')
    measure = Plspm(df, outer_avg, Scheme.CENTROID)
    print(f'  Running bootstrap ({bootstrap_n} iterations)...')
    b_measure = Plspm(df, outer_avg, bootstrap=True, bootstrap_iterations=bootstrap_n)
    print('  Running per-item model...')
    try:
        items_measure = Plspm(df, outer_items, Scheme.CENTROID)
    except Exception as e:
        print(f'  WARNING: per-item model failed ({e}), skipping.')
        items_measure = None
    return measure, b_measure, items_measure


def compute_cr_ave(measure):
    """Composite reliability and AVE per LV."""
    outer = measure.outer_model()
    lvs = measure.inner_summary().index.tolist()
    cr, ave = {}, {}
    for lv in lvs:
        mask = outer.index.str.upper().str.startswith(f'AV{lv.upper()}')
        indicators = outer[mask]
        if indicators.empty:
            continue
        loadings = indicators['loading']
        sum_l = loadings.sum()
        sum_err = (1 - loadings ** 2).sum()
        cr[lv] = sum_l ** 2 / (sum_l ** 2 + sum_err)
        ave[lv] = (loadings ** 2).mean()
    return cr, ave


def compute_pvalues(model, b_measure, bootstrap_n):
    """Direct path p-values and indirect effect p-values via delta method."""
    df_n = bootstrap_n - 1
    boot_te = b_measure.bootstrap().total_effects()
    effects = b_measure.effects()
    rows = []

    for hyp, frm, to in model['inner']:
        key = f'{frm} -> {to}'
        if key not in boot_te.index:
            continue
        r = boot_te.loc[key]
        direct = effects.loc[key, 'direct']
        t = r['t stat.']
        p = 2 * (1 - stats.t.cdf(abs(t), df=df_n))
        rows.append({
            'hypothesis': hyp, 'path': key,
            'type': 'direct', 'estimate': direct,
            't': t, 'p': p,
            'ci_lo': r['perc.025'], 'ci_hi': r['perc.975'],
        })

    for hyp, path_nodes in model['indirect']:
        if len(path_nodes) < 3:
            continue
        segments = [f'{path_nodes[i]} -> {path_nodes[i+1]}' for i in range(len(path_nodes) - 1)]
        if not all(s in boot_te.index for s in segments):
            continue
        seg_rows = [boot_te.loc[s] for s in segments]
        indirect = 1.0
        for r in seg_rows:
            indirect *= r['original']
        se_sq = 0.0
        for i, r in enumerate(seg_rows):
            other = 1.0
            for j, r2 in enumerate(seg_rows):
                if j != i:
                    other *= r2['original']
            se_sq += (other * r['std.error']) ** 2
        se = np.sqrt(se_sq)
        t = indirect / se if se > 0 else 0.0
        p = 2 * (1 - stats.t.cdf(abs(t), df=df_n))
        rows.append({
            'hypothesis': hyp, 'path': ' -> '.join(path_nodes),
            'type': 'indirect', 'estimate': indirect,
            't': t, 'p': p,
            'ci_lo': np.nan, 'ci_hi': np.nan,
        })

    return pd.DataFrame(rows)


# ── Layout ────────────────────────────────────────────────────────────────────

def auto_layout(model):
    lvs = list(model['outer'].keys())
    deps = {lv: set() for lv in lvs}
    for _, frm, to in model['inner']:
        if to in deps:
            deps[to].add(frm)

    levels = {}

    def assign(lv, visited=None):
        if visited is None:
            visited = set()
        if lv in levels:
            return levels[lv]
        if lv in visited:
            return 0
        visited.add(lv)
        levels[lv] = 0 if not deps[lv] else max(assign(d, visited) for d in deps[lv]) + 1
        return levels[lv]

    for lv in lvs:
        assign(lv)

    by_level = defaultdict(list)
    for lv, lvl in levels.items():
        by_level[lvl].append(lv)

    max_level = max(by_level) if by_level else 0
    positions = {}
    for lvl, group in by_level.items():
        group = sorted(group)
        x = lvl / max(max_level, 1)
        for i, lv in enumerate(group):
            y = (i + 1) / (len(group) + 1)
            positions[lv] = (x, y)
    return positions


# ── LaTeX Diagram ─────────────────────────────────────────────────────────────

def generate_latex(model, measure, pvalues_df, layout, outdir):
    latex_dir = os.path.join(outdir, 'latex')
    os.makedirs(latex_dir, exist_ok=True)
    outer = measure.outer_model()
    effects = measure.effects()

    def tikz_pos(lv):
        x, y = layout[lv]
        return x * 10 + 1, y * 8 + 0.5

    lines = [
        r'\documentclass{article}',
        r'\usepackage{tikz}',
        r'\usetikzlibrary{arrows,bending,arrows.meta}',
        r'\begin{document}',
        r'\pagestyle{empty}',
        r'',
        r'\begin{tikzpicture}[node distance=1.7cm]',
        r'',
    ]

    for lv in model['outer']:
        tx, ty = tikz_pos(lv)
        lines.append(f'    \\node ({lv}) [draw, circle] at ({tx:.1f},{ty:.1f}) {{{lv}}};')
    lines.append('')

    for lv, indicators in model['outer'].items():
        tx, ty = tikz_pos(lv)
        n = len(indicators)
        x_frac = layout[lv][0]
        y_frac = layout[lv][1]

        for i, ind in enumerate(indicators):
            ind_u = ind.upper()
            avg_col = f'Av{ind_u}'
            try:
                load = outer.loc[avg_col, 'loading']
            except KeyError:
                load = 0.0

            offset = (i - (n - 1) / 2) * 1.4

            if x_frac < 0.3:
                ix, iy = tx - 3.0, ty + offset
            elif x_frac > 0.7:
                ix, iy = tx + 3.0, ty + offset
            elif y_frac < 0.5:
                ix, iy = tx + offset, ty + 2.5
            else:
                ix, iy = tx + offset, ty - 2.5

            lines.append(f'    \\node ({ind}) [draw, rectangle] at ({ix:.1f},{iy:.1f}) {{{ind}}};')
            lines.append(
                f'    \\draw [-{{Latex[length=3mm]}}] ({lv}) -- '
                f'node[auto,font=\\small] {{{load:.2f}}} ({ind});'
            )
        lines.append('')

    for hyp, frm, to in model['inner']:
        key = f'{frm} -> {to}'
        try:
            coef = effects.loc[key, 'direct']
        except KeyError:
            coef = 0.0
        row = pvalues_df[(pvalues_df['path'] == key) & (pvalues_df['type'] == 'direct')]
        p_val = row.iloc[0]['p'] if not row.empty else float('nan')
        sig = 's' if (not np.isnan(p_val) and p_val < 0.05) else 'ns'
        p_str = f'{p_val:.3f}' if not np.isnan(p_val) else '?'
        label_parts = []
        if hyp:
            label_parts.append(f'${hyp}$')
        label_parts.append(f'{coef:.3f} p{p_str} {sig}')
        label = ' '.join(label_parts)
        lines.append(
            f'    \\draw [-{{Latex[length=3mm]}}] ({frm}) -- '
            f'node[right,text width=1.7cm,font=\\small] {{{label}}} ({to});'
        )
    lines.append('')

    for hyp, path_nodes in model['indirect']:
        if len(path_nodes) < 3:
            continue
        frm, to = path_nodes[0], path_nodes[-1]
        row = pvalues_df[
            (pvalues_df['path'] == ' -> '.join(path_nodes)) & (pvalues_df['type'] == 'indirect')
        ]
        if row.empty:
            continue
        est = row.iloc[0]['estimate']
        p_val = row.iloc[0]['p']
        sig = 's' if p_val < 0.05 else 'ns'
        label_parts = []
        if hyp:
            label_parts.append(f'${hyp}$')
        label_parts.append(f'{est:.3f} p{p_val:.3f} {sig}')
        label = ' '.join(label_parts)
        fx, fy = tikz_pos(frm)
        tx2, ty2 = tikz_pos(to)
        med = path_nodes[1]
        _, my_frac = layout.get(med, (0.5, 0.5))
        cy = fy + 2.5 if my_frac < 0.5 else fy - 2.5
        cx = (fx + tx2) / 2
        lines.append(
            f'    \\draw [-{{Latex[length=3mm]}},blue,dashed]\n'
            f'        ({frm}.{"north" if my_frac < 0.5 else "south"}) '
            f'.. controls ({cx:.1f},{cy:.1f}) and ({cx:.1f},{cy:.1f}) ..\n'
            f'        node[pos=0.3,{"above" if my_frac < 0.5 else "below"},'
            f'text width=1.7cm,font=\\small] {{{label}}} '
            f'({to}.{"north" if my_frac < 0.5 else "south"});'
        )
    lines.append('')

    lines += [r'\end{tikzpicture}', r'', r'\end{document}', '']

    out_path = os.path.join(latex_dir, 'diagram.tex')
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'  Written: {out_path}')
    return latex_dir


def compile_latex(latex_dir):
    """Compile diagram.tex → diagram.pdf using pdflatex."""
    tex_path = os.path.join(latex_dir, 'diagram.tex')
    try:
        result = subprocess.run(
            ['/usr/bin/pdflatex', '-interaction=nonstopmode',
             f'-output-directory={latex_dir}', tex_path],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode == 0:
            print(f'  Written: {latex_dir}/diagram.pdf')
        else:
            print(f'  WARNING: pdflatex returned non-zero. See {latex_dir}/diagram.log')
    except FileNotFoundError:
        print('  WARNING: pdflatex not found — skipping PDF compilation.')
    except subprocess.TimeoutExpired:
        print('  WARNING: pdflatex timed out.')


# ── HTML Helpers ──────────────────────────────────────────────────────────────

def sig_stars(p):
    if np.isnan(p):
        return '—'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def fmt_p(p):
    if pd.isna(p):
        return '—'
    if p < 0.001:
        return '<0.001'
    return f'{p:.3f}'


def df_to_html(df, index=True):
    return df.to_html(classes='tbl', border=0, index=index, na_rep='—')


# ── Interactive Diagram (SVG + JS) ────────────────────────────────────────────

def build_diagram_html(model, measure, pvalues_df, layout, cr, ave):
    """
    Build an interactive SVG diagram with draggable nodes.
    Nodes (LV circles and indicator rectangles) can be dragged freely.
    Click any node to see its statistics in a side panel.
    Returns an HTML string (SVG + script + info panel).
    """
    W, H = 1120, 580
    LV_R = 40
    IND_W, IND_H = 60, 28
    LV_X_MIN, LV_X_MAX = 220, 900
    LV_Y_MIN, LV_Y_MAX = 100, 500

    outer   = measure.outer_model()
    effects = measure.effects()
    inner_sum = measure.inner_summary()

    def sp(lv):
        x, y = layout[lv]
        return (int(x * (LV_X_MAX - LV_X_MIN) + LV_X_MIN),
                int(y * (LV_Y_MAX - LV_Y_MIN) + LV_Y_MIN))

    # ── Build JSON data ───────────────────────────────────────────────────────
    lv_data = {}
    for lv in model['outer']:
        x, y = sp(lv)
        r2 = float(inner_sum.loc[lv, 'r_squared']) if lv in inner_sum.index else 0.0
        lv_data[lv] = {
            'x': x, 'y': y, 'r': LV_R,
            'label': lv,
            'fullLabel': model['labels'].get(lv, lv),
            'r2':  round(r2, 4),
            'cr':  round(float(cr.get(lv, 0)), 4),
            'ave': round(float(ave.get(lv, 0)), 4),
        }

    ind_data = {}
    for lv, indicators in model['outer'].items():
        lx, ly = sp(lv)
        x_frac, y_frac = layout[lv]
        n = len(indicators)
        for i, ind in enumerate(indicators):
            ind_u = ind.upper()
            avg_col = f'Av{ind_u}'
            try:
                row = outer.loc[avg_col]
                loading      = round(float(row['loading']), 4)
                weight       = round(float(row['weight']), 4)
                communality  = round(float(row.get('communality', 0)), 4)
                redundancy   = round(float(row.get('redundancy', 0)), 4)
            except KeyError:
                loading = weight = communality = redundancy = 0.0

            offset  = (i - (n - 1) / 2)
            spacing = IND_H + 12

            if x_frac < 0.3:
                ix, iy = lx - 140, ly + offset * spacing - IND_H / 2
            elif x_frac > 0.7:
                ix, iy = lx + 90,  ly + offset * spacing - IND_H / 2
            elif y_frac < 0.5:
                ix = lx + offset * (IND_W + 12) - IND_W / 2
                iy = ly - 88
            else:
                ix = lx + offset * (IND_W + 12) - IND_W / 2
                iy = ly + 62

            ind_data[ind_u] = {
                'x': int(ix), 'y': int(iy),
                'w': IND_W, 'h': IND_H,
                'label': ind_u,
                'fullLabel': model.get('indicator_labels', {}).get(ind_u, ind_u),
                'lv': lv,
                'loading': loading, 'weight': weight,
                'communality': communality, 'redundancy': redundancy,
            }

    direct_edges = []
    for hyp, frm, to in model['inner']:
        key = f'{frm} -> {to}'
        try:
            coef = round(float(effects.loc[key, 'direct']), 4)
        except KeyError:
            coef = 0.0
        row = pvalues_df[(pvalues_df['path'] == key) & (pvalues_df['type'] == 'direct')]
        if not row.empty:
            p_val = float(row.iloc[0]['p'])
            t_val = float(row.iloc[0]['t'])
            ci_lo = float(row.iloc[0]['ci_lo'])
            ci_hi = float(row.iloc[0]['ci_hi'])
        else:
            p_val = t_val = ci_lo = ci_hi = float('nan')
        sig = sig_stars(p_val) if not np.isnan(p_val) else '—'
        direct_edges.append({
            'from': frm, 'to': to, 'hyp': hyp,
            'coef': coef, 'p': None if np.isnan(p_val) else round(p_val, 4),
            't': None if np.isnan(t_val) else round(t_val, 4),
            'ci_lo': None if np.isnan(ci_lo) else round(ci_lo, 4),
            'ci_hi': None if np.isnan(ci_hi) else round(ci_hi, 4),
            'sig': sig,
        })

    indirect_edges = []
    for hyp, path_nodes in model['indirect']:
        path_str = ' -> '.join(path_nodes)
        row = pvalues_df[(pvalues_df['path'] == path_str) & (pvalues_df['type'] == 'indirect')]
        if row.empty:
            continue
        est   = round(float(row.iloc[0]['estimate']), 4)
        p_val = float(row.iloc[0]['p'])
        t_val = float(row.iloc[0]['t'])
        sig   = sig_stars(p_val)
        med_y = layout.get(path_nodes[1], (0.5, 0.5))[1]
        indirect_edges.append({
            'path': path_nodes, 'hyp': hyp,
            'est': est, 'p': round(p_val, 4), 't': round(t_val, 4), 'sig': sig,
            'medAbove': med_y < 0.5,
        })

    data_json = json.dumps({'lv': lv_data, 'ind': ind_data,
                            'direct': direct_edges, 'indirect': indirect_edges},
                           indent=2)

    # ── HTML + JS template ───────────────────────────────────────────────────
    return f'''<div style="position:relative;user-select:none;width:100%;height:100%">
<svg id="diagram-svg" xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 {W} {H}" width="100%" height="100%"
     style="background:#f8fafc;border-radius:8px;display:block;cursor:default">
  <defs>
    <marker id="d-arr"          markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto"><polygon points="0 0,10 3.5,0 7" fill="#555"/></marker>
    <marker id="d-arr-green"    markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto"><polygon points="0 0,10 3.5,0 7" fill="#059669"/></marker>
    <marker id="d-arr-red"      markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto"><polygon points="0 0,10 3.5,0 7" fill="#ef4444"/></marker>
    <marker id="d-arr-blue"     markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto"><polygon points="0 0,10 3.5,0 7" fill="#3b82f6"/></marker>
    <marker id="d-arr-red-dash" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto"><polygon points="0 0,10 3.5,0 7" fill="#ef4444"/></marker>
  </defs>
  <g id="diagram-content"></g>
</svg>
<div id="d-info" style="display:none;position:absolute;right:4px;top:4px;width:210px;
     background:white;border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px;
     font-size:0.77rem;z-index:20;box-shadow:0 2px 10px rgba(0,0,0,.12);">
  <button onclick="document.getElementById('d-info').style.display='none'"
    style="float:right;border:none;background:none;cursor:pointer;color:#94a3b8;font-size:1.1rem;line-height:1">×</button>
  <div id="d-info-body"></div>
</div>
</div>
<script>
(function(){{
  const D = {data_json};
  const svg  = document.getElementById('diagram-svg');
  const grp  = document.getElementById('diagram-content');
  const info = document.getElementById('d-info');
  const body = document.getElementById('d-info-body');

  /* Mutable node positions */
  const pos = {{}};
  Object.entries(D.lv).forEach(([k,v])  => {{ pos[k] = {{x:v.x, y:v.y}}; }});
  Object.entries(D.ind).forEach(([k,v]) => {{ pos[k] = {{x:v.x, y:v.y}}; }});

  let drag = null; /* {{id, ox, oy, moved}} */
  let selected = null;

  /* ── group/tether state (default: all LVs locked to their indicators) ── */
  const locked = {{}};
  Object.keys(D.lv).forEach(k => {{ locked[k] = true; }});
  let groupOffsets = {{}};

  /* ── edge tooltip data registry (rebuilt each render) ── */
  let edgeData = [];

  /* ── geometry ─────────────────────────────────────────────────────────── */
  function circleEdge(cx, cy, r, tx, ty) {{
    const dx=tx-cx, dy=ty-cy, l=Math.hypot(dx,dy)||1;
    return {{x:cx+dx/l*r, y:cy+dy/l*r}};
  }}
  function circleRecv(cx, cy, r, fx, fy, extra) {{
    const dx=cx-fx, dy=cy-fy, l=Math.hypot(dx,dy)||1;
    return {{x:cx-dx/l*(r+extra), y:cy-dy/l*(r+extra)}};
  }}
  function rectCenter(id) {{
    const p=pos[id], d=D.ind[id]; return {{x:p.x+d.w/2, y:p.y+d.h/2}};
  }}
  function rectEdge(id, tx, ty) {{
    const p=pos[id], d=D.ind[id];
    const cx=p.x+d.w/2, cy=p.y+d.h/2;
    const dx=tx-cx, dy=ty-cy, hw=d.w/2, hh=d.h/2;
    if (Math.abs(dx)*hh > Math.abs(dy)*hw) {{
      const s=hw/Math.abs(dx); return {{x:cx+dx*s, y:cy+dy*s}};
    }} else {{
      const s=hh/Math.abs(dy); return {{x:cx+dx*s, y:cy+dy*s}};
    }}
  }}

  /* ── helpers ──────────────────────────────────────────────────────────── */
  const fmtN = v => (v===null||v===undefined) ? '—' : v.toFixed(4);
  const fmtP = v => (v===null) ? '—' : (v<0.001 ? '<0.001' : v.toFixed(3));
  const sigCol  = p => (p===null||p>=0.05) ? '#dc2626' : '#059669';
  const markSig = p => (p===null||p>=0.05) ? 'url(#d-arr-red)' : 'url(#d-arr-green)';

  const _sub = {{'0':'₀','1':'₁','2':'₂','3':'₃','4':'₄','5':'₅','6':'₆','7':'₇','8':'₈','9':'₉','a':'ₐ','b':'ᵦ'}};
  function fmtHyp(h) {{ return h.replace(/[0-9ab]/g, c => _sub[c]||c); }}

  /* ── diagram font scale (default 1.0) ─────────────────────────────────── */
  let _fsc = 1.0;

  function txt(x,y,s,sz,fill,anchor,bold,italic) {{
    const fw = bold   ? 'font-weight="bold"'   : '';
    const fi = italic ? 'font-style="italic"'  : '';
    return `<text x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" text-anchor="${{anchor||'middle'}}"
      font-size="${{(sz*_fsc).toFixed(1)}}" fill="${{fill}}" ${{fw}} ${{fi}}
      font-family="system-ui,sans-serif" style="pointer-events:none">${{s}}</text>`;
  }}

  /* ── render ───────────────────────────────────────────────────────────── */
  function render() {{
    let out = [];
    edgeData = [];

    /* 1 — indirect curved arrows (hit-area + visible) */
    D.indirect.forEach(edge => {{
      const f=edge.path[0], t=edge.path[edge.path.length-1];
      const fp=pos[f], tp=pos[t], fr=D.lv[f].r, tr=D.lv[t].r;
      const s=circleEdge(fp.x,fp.y,fr,tp.x,tp.y);
      const e2=circleRecv(tp.x,tp.y,tr,fp.x,fp.y,12);
      const cx=(s.x+e2.x)/2;
      const cy = edge.medAbove ? Math.min(s.y,e2.y)-70 : Math.max(s.y,e2.y)+70;
      const sig2 = (edge.p!==null&&edge.p<0.05);
      const col = sig2 ? '#2563eb' : '#ef4444';
      const mrkr = sig2 ? 'url(#d-arr-blue)' : 'url(#d-arr-red-dash)';
      const pLbl = edge.p!==null ? (edge.p<0.001?'p<0.001':'p='+edge.p.toFixed(3)) : '—';
      const hypPart = edge.hyp ? fmtHyp(edge.hyp)+' ' : '';
      const lbl = hypPart+edge.est.toFixed(3)+' '+edge.sig+' '+pLbl;
      const eid = edgeData.length;
      edgeData.push({{type:'indirect', edge}});
      out.push(`<path d="M${{s.x.toFixed(1)}},${{s.y.toFixed(1)}} Q${{cx.toFixed(1)}},${{cy.toFixed(1)}} ${{e2.x.toFixed(1)}},${{e2.y.toFixed(1)}}"
        fill="none" stroke="transparent" stroke-width="14" data-eid="${{eid}}" class="ehit" style="cursor:crosshair"/>`);
      out.push(`<path d="M${{s.x.toFixed(1)}},${{s.y.toFixed(1)}} Q${{cx.toFixed(1)}},${{cy.toFixed(1)}} ${{e2.x.toFixed(1)}},${{e2.y.toFixed(1)}}"
        fill="none" stroke="${{col}}" stroke-width="1.8" stroke-dasharray="7,3" marker-end="${{mrkr}}" style="pointer-events:none"/>`);
      out.push(txt(cx,cy-9,lbl,10,col,'middle'));
    }});

    /* 2 — direct path arrows (LV→LV) */
    D.direct.forEach(edge => {{
      const fp=pos[edge.from], tp=pos[edge.to];
      const fr=D.lv[edge.from].r, tr=D.lv[edge.to].r;
      const s=circleEdge(fp.x,fp.y,fr,tp.x,tp.y);
      const e2=circleRecv(tp.x,tp.y,tr,fp.x,fp.y,12);
      const mx=(s.x+e2.x)/2, my=(s.y+e2.y)/2;
      const col = sigCol(edge.p);
      const eid = edgeData.length;
      edgeData.push({{type:'direct', edge}});
      out.push(`<line x1="${{s.x.toFixed(1)}}" y1="${{s.y.toFixed(1)}}" x2="${{e2.x.toFixed(1)}}" y2="${{e2.y.toFixed(1)}}"
        stroke="transparent" stroke-width="14" data-eid="${{eid}}" class="ehit" style="cursor:crosshair"/>`);
      out.push(`<line x1="${{s.x.toFixed(1)}}" y1="${{s.y.toFixed(1)}}" x2="${{e2.x.toFixed(1)}}" y2="${{e2.y.toFixed(1)}}"
        stroke="${{col}}" stroke-width="2.5" marker-end="${{markSig(edge.p)}}" style="pointer-events:none"/>`);
      if (edge.hyp) {{
        const ns = (edge.p===null||edge.p>=0.05);
        out.push(txt(mx,my-17,fmtHyp(edge.hyp),13,col,'middle',true,ns));
      }}
      out.push(txt(mx,my-4,edge.coef.toFixed(3)+' '+edge.sig,10,col,'middle'));
      const pStr = edge.p===null ? 'p=—' : (edge.p<0.001?'p<0.001':'p='+edge.p.toFixed(3));
      out.push(txt(mx,my+9,pStr,9,col,'middle',false,false));
    }});

    /* 3 — indicator arrows (LV circle → indicator rect) */
    Object.entries(D.ind).forEach(([id,d]) => {{
      const lvp=pos[d.lv], rc=rectCenter(id);
      const s=circleEdge(lvp.x,lvp.y,D.lv[d.lv].r,rc.x,rc.y);
      const e2=rectEdge(id,lvp.x,lvp.y);
      const mx=(s.x+e2.x)/2, my=(s.y+e2.y)/2;
      const eid = edgeData.length;
      edgeData.push({{type:'indicator', indId:id, ind:d}});
      out.push(`<line x1="${{s.x.toFixed(1)}}" y1="${{s.y.toFixed(1)}}" x2="${{e2.x.toFixed(1)}}" y2="${{e2.y.toFixed(1)}}"
        stroke="transparent" stroke-width="12" data-eid="${{eid}}" class="ehit" style="cursor:crosshair"/>`);
      out.push(`<line x1="${{s.x.toFixed(1)}}" y1="${{s.y.toFixed(1)}}" x2="${{e2.x.toFixed(1)}}" y2="${{e2.y.toFixed(1)}}"
        stroke="#94a3b8" stroke-width="1.5" marker-end="url(#d-arr)" style="pointer-events:none"/>`);
      out.push(txt(mx,my-4,d.loading.toFixed(2),9,'#64748b','middle'));
    }});

    /* 4 — indicator rectangles (draggable) */
    Object.entries(D.ind).forEach(([id,d]) => {{
      const p=pos[id], isSel=(selected===id);
      const sc=isSel?'#1d4ed8':'#94a3b8', sw=isSel?2:1.5;
      out.push(`<rect x="${{p.x.toFixed(1)}}" y="${{p.y.toFixed(1)}}" width="${{d.w}}" height="${{d.h}}"
        rx="4" fill="${{isSel?'#eff6ff':'white'}}" stroke="${{sc}}" stroke-width="${{sw}}"
        data-nid="${{id}}" class="nd" style="cursor:grab"/>`);
      out.push(`<text x="${{(p.x+d.w/2).toFixed(1)}}" y="${{(p.y+d.h/2+4.5).toFixed(1)}}"
        text-anchor="middle" font-size="${{(11*_fsc).toFixed(1)}}" fill="#374151" font-family="system-ui,sans-serif"
        data-nid="${{id}}" class="nd" style="cursor:grab;pointer-events:all">${{id}}</text>`);
    }});

    /* 5 — LV circles with label + lock badge (draggable, on top) */
    Object.entries(D.lv).forEach(([id,d]) => {{
      const p=pos[id], isSel=(selected===id);
      const sc=isSel?'#1d4ed8':'#3b82f6', sw=isSel?3.5:2.5;
      const lk=locked[id];
      out.push(`<circle cx="${{p.x.toFixed(1)}}" cy="${{p.y.toFixed(1)}}" r="${{d.r}}"
        fill="#eff6ff" stroke="${{sc}}" stroke-width="${{sw}}"
        data-nid="${{id}}" class="nd" style="cursor:grab"/>`);
      out.push(`<text x="${{p.x.toFixed(1)}}" y="${{(p.y-2).toFixed(1)}}"
        text-anchor="middle" font-size="${{(13*_fsc).toFixed(1)}}" fill="#1e40af" font-weight="bold"
        font-family="system-ui,sans-serif" data-nid="${{id}}" class="nd"
        style="cursor:grab;pointer-events:all">${{id}}</text>`);
      out.push(`<rect x="${{(p.x-13).toFixed(1)}}" y="${{(p.y+11).toFixed(1)}}" width="26" height="16" rx="5"
        fill="${{lk?'#dbeafe':'#f1f5f9'}}" stroke="${{lk?'#3b82f6':'#cbd5e1'}}" stroke-width="1.2"
        data-lock="${{id}}" class="lktog" style="cursor:pointer"/>`);
      out.push(`<text x="${{p.x.toFixed(1)}}" y="${{(p.y+22).toFixed(1)}}"
        text-anchor="middle" font-size="${{(10*_fsc).toFixed(1)}}" fill="${{lk?'#1d4ed8':'#6b7280'}}"
        font-family="system-ui,sans-serif" data-lock="${{id}}" class="lktog"
        style="cursor:pointer;pointer-events:all">${{lk?'🔒':'🔓'}}</text>`);
    }});

    grp.innerHTML = out.join('\\n');

    grp.querySelectorAll('.nd').forEach(el => {{
      el.addEventListener('mousedown',  onDown);
      el.addEventListener('touchstart', onTouch, {{passive:false}});
    }});
    grp.querySelectorAll('.lktog').forEach(el => {{
      el.addEventListener('click', e => {{
        e.stopPropagation();
        const lid = el.dataset.lock;
        locked[lid] = !locked[lid];
        render();
      }});
      el.addEventListener('mousedown', e => e.stopPropagation());
    }});
    grp.querySelectorAll('.ehit').forEach(el => {{
      el.addEventListener('mouseover', showLineTip);
      el.addEventListener('mouseout',  hideLineTip);
      el.addEventListener('mousemove', moveLineTip);
    }});
  }}

  /* ── info panel (click on node) ──────────────────────────────────────── */
  function showInfo(id) {{
    selected = id;
    let h = '';
    if (D.lv[id]) {{
      const d=D.lv[id];
      const lkTxt = locked[id] ? '🔒 Indicators grouped' : '🔓 Indicators free';
      h = `<strong style="color:#1e40af">${{id}}</strong>&nbsp;
           <span style="color:#64748b;font-size:0.72rem">${{d.fullLabel}}</span>
           <hr style="margin:6px 0;border-color:#e2e8f0">
           <table style="width:100%;border-collapse:collapse;font-size:0.77rem">
           <tr><td>R²</td><td style="text-align:right;font-weight:600">${{fmtN(d.r2)}}</td></tr>
           <tr><td>CR</td><td style="text-align:right;font-weight:600">${{fmtN(d.cr)}}</td></tr>
           <tr><td>AVE</td><td style="text-align:right;font-weight:600">${{fmtN(d.ave)}}</td></tr>
           </table>
           <div style="margin-top:6px;color:#3b82f6;font-size:0.72rem">${{lkTxt}}</div>
           <div style="margin-top:3px;color:#64748b;font-size:0.72rem">Click+drag to move · click 🔒 to toggle</div>`;
    }} else if (D.ind[id]) {{
      const d=D.ind[id];
      h = `<strong style="color:#374151">${{id}}</strong>&nbsp;
           <span style="color:#64748b;font-size:0.72rem">${{d.fullLabel}}</span>
           <div style="color:#94a3b8;font-size:0.72rem">→ ${{d.lv}}</div>
           <hr style="margin:6px 0;border-color:#e2e8f0">
           <table style="width:100%;border-collapse:collapse;font-size:0.77rem">
           <tr><td>Loading</td><td style="text-align:right;font-weight:600">${{fmtN(d.loading)}}</td></tr>
           <tr><td>Weight</td><td style="text-align:right;font-weight:600">${{fmtN(d.weight)}}</td></tr>
           <tr><td>Communality</td><td style="text-align:right;font-weight:600">${{fmtN(d.communality)}}</td></tr>
           <tr><td>Redundancy</td><td style="text-align:right;font-weight:600">${{fmtN(d.redundancy)}}</td></tr>
           </table>`;
    }}
    body.innerHTML = h;
    info.style.display = 'block';
    render();
  }}

  /* ── line hover tooltip ───────────────────────────────────────────────── */
  /* NOTE: line-tip div lives outside this script block — use lazy lookup    */
  let _lineTip = null;
  function lineTip() {{ return _lineTip || (_lineTip = document.getElementById('line-tip')); }}

  function showLineTip(e) {{
    const data = edgeData[+e.currentTarget.dataset.eid];
    if (!data) return;
    lineTip().innerHTML = buildTipHtml(data);
    lineTip().style.display = 'block';
    moveLineTip(e);
  }}
  function hideLineTip() {{ lineTip().style.display = 'none'; }}
  function moveLineTip(e) {{
    const tip = lineTip();
    const x = e.clientX+16, y = e.clientY-12;
    const vw = window.innerWidth, vh = window.innerHeight;
    const tw = tip.offsetWidth||210, th = tip.offsetHeight||160;
    tip.style.left = (x+tw > vw-6 ? e.clientX-tw-12 : x) + 'px';
    tip.style.top  = (y+th > vh-6 ? e.clientY-th-12 : y) + 'px';
  }}
  function buildTipHtml(data) {{
    const row = (k,v) =>
      `<tr><td style="color:#64748b;padding:2px 0;white-space:nowrap">${{k}}</td>
       <td style="text-align:right;font-weight:600;padding:2px 0 2px 14px">${{v}}</td></tr>`;
    let title='', sub='', rows='';
    if (data.type === 'direct') {{
      const e=data.edge;
      const sc2 = (e.p===null||e.p>=0.05) ? '#dc2626' : '#059669';
      title = (e.hyp ? fmtHyp(e.hyp)+'&nbsp;&nbsp;' : '') + `${{e.from}} &rarr; ${{e.to}}`;
      sub   = 'Direct structural path';
      rows  = [
        row('Coefficient', e.coef.toFixed(4)),
        row('t-statistic', e.t.toFixed(4)),
        row('p-value',     fmtP(e.p)),
        row('Significance',`<span style="color:${{sc2}};font-weight:700">${{e.sig}}</span>`),
        row('95% CI',      (!isNaN(e.ci_lo) ? `[${{e.ci_lo.toFixed(4)}}, ${{e.ci_hi.toFixed(4)}}]` : '—')),
      ].join('');
    }} else if (data.type === 'indirect') {{
      const e=data.edge;
      const sc2 = (e.p===null||e.p>=0.05) ? '#ef4444' : '#2563eb';
      title = (e.hyp ? fmtHyp(e.hyp)+'&nbsp;&nbsp;' : '') + e.path.join(' &rarr; ');
      sub   = 'Indirect / mediation path';
      rows  = [
        row('Estimate',    e.est.toFixed(4)),
        row('t-statistic', e.t.toFixed(4)),
        row('p-value',     fmtP(e.p)),
        row('Significance',`<span style="color:${{sc2}};font-weight:700">${{e.sig}}</span>`),
      ].join('');
    }} else {{
      const d=data.ind, id=data.indId;
      title = `${{d.lv}} &rarr; ${{id}}`;
      sub   = d.fullLabel;
      rows  = [
        row('Loading',     d.loading.toFixed(4)),
        row('Weight',      d.weight.toFixed(4)),
        row('Communality', d.communality.toFixed(4)),
        row('Redundancy',  d.redundancy.toFixed(4)),
      ].join('');
    }}
    return `<div style="font-weight:700;font-size:0.82rem;color:#1e40af;margin-bottom:2px">${{title}}</div>
      <div style="font-size:0.71rem;color:#64748b;margin-bottom:6px">${{sub}}</div>
      <table style="width:100%;border-collapse:collapse;font-size:0.77rem">${{rows}}</table>`;
  }}

  /* ── SVG coordinate helper (uses viewBox so scaling is always correct) ── */
  function svgPt(e) {{
    const r  = svg.getBoundingClientRect();
    const vb = svg.viewBox.baseVal;
    const sx = vb.width  / r.width;
    const sy = vb.height / r.height;
    return {{x:(e.clientX-r.left)*sx, y:(e.clientY-r.top)*sy}};
  }}

  /* ── mouse drag ───────────────────────────────────────────────────────── */
  function onDown(e) {{
    e.preventDefault(); e.stopPropagation();
    const id=e.currentTarget.dataset.nid; if(!id) return;
    const p=svgPt(e);
    drag={{id, ox:p.x-pos[id].x, oy:p.y-pos[id].y, moved:false}};
    groupOffsets = {{}};
    if (D.lv[id] && locked[id]) {{
      Object.entries(D.ind).forEach(([indId, d]) => {{
        if (d.lv === id) groupOffsets[indId] = {{dx:pos[indId].x-pos[id].x, dy:pos[indId].y-pos[id].y}};
      }});
    }}
  }}
  window.addEventListener('mousemove', e => {{
    if (!drag) return;
    drag.moved = true;
    const p=svgPt(e);
    const nx=p.x-drag.ox, ny=p.y-drag.oy;
    pos[drag.id].x=nx; pos[drag.id].y=ny;
    Object.entries(groupOffsets).forEach(([indId, off]) => {{
      pos[indId].x = nx+off.dx; pos[indId].y = ny+off.dy;
    }});
    render();
  }});
  window.addEventListener('mouseup', () => {{
    if (drag && !drag.moved) showInfo(drag.id);
    drag=null; groupOffsets={{}};
  }});

  /* ── touch drag ───────────────────────────────────────────────────────── */
  function onTouch(e) {{
    if (e.touches.length!==1) return;
    e.preventDefault();
    const id=e.currentTarget.dataset.nid; if(!id) return;
    const p=svgPt(e.touches[0]);
    drag={{id, ox:p.x-pos[id].x, oy:p.y-pos[id].y, moved:false}};
    groupOffsets = {{}};
    if (D.lv[id] && locked[id]) {{
      Object.entries(D.ind).forEach(([indId, d]) => {{
        if (d.lv === id) groupOffsets[indId] = {{dx:pos[indId].x-pos[id].x, dy:pos[indId].y-pos[id].y}};
      }});
    }}
  }}
  svg.addEventListener('touchmove', e => {{
    if (!drag||e.touches.length!==1) return;
    e.preventDefault(); drag.moved=true;
    const p=svgPt(e.touches[0]);
    const nx=p.x-drag.ox, ny=p.y-drag.oy;
    pos[drag.id].x=nx; pos[drag.id].y=ny;
    Object.entries(groupOffsets).forEach(([indId, off]) => {{
      pos[indId].x = nx+off.dx; pos[indId].y = ny+off.dy;
    }});
    render();
  }}, {{passive:false}});
  svg.addEventListener('touchend', () => {{ drag=null; groupOffsets={{}}; }});

  /* expose font-scale to outer scope so toolbar buttons can call diagFontSize() */
  window._diagSetFsc = function(v) {{ _fsc = v; render(); }};
  window._diagGetFsc = function() {{ return _fsc; }};

  render();
}})();
</script>'''


def build_svg(model, measure, pvalues_df, layout):
    W, H = 1100, 560
    LV_R = 36
    IND_W, IND_H = 56, 28
    LV_X_MIN, LV_X_MAX = 200, 900
    LV_Y_MIN, LV_Y_MAX = 90, 470

    def sp(lv):
        x, y = layout[lv]
        return int(x * (LV_X_MAX - LV_X_MIN) + LV_X_MIN), \
               int(y * (LV_Y_MAX - LV_Y_MIN) + LV_Y_MIN)

    outer = measure.outer_model()
    effects = measure.effects()
    els = []

    els.append('<defs>')
    for mid, col in [('arr', '#555'), ('arr-blue', '#3b82f6'),
                     ('arr-green', '#059669'), ('arr-red', '#ef4444')]:
        els.append(
            f'<marker id="{mid}" markerWidth="10" markerHeight="7" '
            f'refX="9" refY="3.5" orient="auto">'
            f'<polygon points="0 0,10 3.5,0 7" fill="{col}"/></marker>'
        )
    els.append('</defs>')

    for hyp, frm, to in model['inner']:
        fx, fy = sp(frm)
        tx, ty = sp(to)
        key = f'{frm} -> {to}'
        try:
            coef = effects.loc[key, 'direct']
        except KeyError:
            coef = 0.0
        row = pvalues_df[(pvalues_df['path'] == key) & (pvalues_df['type'] == 'direct')]
        p_val = row.iloc[0]['p'] if not row.empty else float('nan')
        sig = sig_stars(p_val)
        green = not np.isnan(p_val) and p_val < 0.05
        color = '#059669' if green else '#ef4444'
        mid_id = 'arr-green' if green else 'arr-red'

        dx, dy = tx - fx, ty - fy
        ln = (dx ** 2 + dy ** 2) ** 0.5 or 1
        sx, sy = fx + dx / ln * LV_R, fy + dy / ln * LV_R
        ex, ey = tx - dx / ln * (LV_R + 10), ty - dy / ln * (LV_R + 10)
        mx, my = (sx + ex) / 2, (sy + ey) / 2

        els.append(
            f'<line x1="{sx:.0f}" y1="{sy:.0f}" x2="{ex:.0f}" y2="{ey:.0f}" '
            f'stroke="{color}" stroke-width="2.5" marker-end="url(#{mid_id})"/>'
        )
        lbl = f'{coef:.3f} {sig}'
        if hyp:
            els.append(
                f'<text x="{mx:.0f}" y="{my - 9:.0f}" text-anchor="middle" '
                f'font-size="11" fill="{color}" font-weight="bold">{hyp}</text>'
            )
        els.append(
            f'<text x="{mx:.0f}" y="{my + 3:.0f}" text-anchor="middle" '
            f'font-size="11" fill="{color}">{lbl}</text>'
        )

    for hyp, path_nodes in model['indirect']:
        if len(path_nodes) < 3:
            continue
        frm, to = path_nodes[0], path_nodes[-1]
        fx, fy = sp(frm)
        tx, ty = sp(to)
        row = pvalues_df[
            (pvalues_df['path'] == ' -> '.join(path_nodes)) & (pvalues_df['type'] == 'indirect')
        ]
        if row.empty:
            continue
        est = row.iloc[0]['estimate']
        p_val = row.iloc[0]['p']
        sig = sig_stars(p_val)
        med = path_nodes[1]
        _, my_frac = layout.get(med, (0.5, 0.5))
        cy = fy - 65 if my_frac < 0.5 else fy + 65
        cx = (fx + tx) / 2
        lbl = f'{hyp}: {est:.3f} {sig}' if hyp else f'{est:.3f} {sig}'
        els.append(
            f'<path d="M {fx} {fy} Q {cx:.0f} {cy:.0f} {tx} {ty}" '
            f'fill="none" stroke="#3b82f6" stroke-width="1.8" '
            f'stroke-dasharray="7,3" marker-end="url(#arr-blue)"/>'
        )
        els.append(
            f'<text x="{cx:.0f}" y="{cy - 6:.0f}" text-anchor="middle" '
            f'font-size="11" fill="#2563eb">{lbl}</text>'
        )

    for lv, indicators in model['outer'].items():
        lx, ly = sp(lv)
        n = len(indicators)
        x_frac = layout[lv][0]
        y_frac = layout[lv][1]

        for i, ind in enumerate(indicators):
            ind_u = ind.upper()
            avg_col = f'Av{ind_u}'
            try:
                load = outer.loc[avg_col, 'loading']
            except KeyError:
                load = 0.0

            offset = (i - (n - 1) / 2)
            spacing = IND_H + 10

            if x_frac < 0.3:
                ix = lx - 120
                iy = ly + offset * spacing - IND_H / 2
                ax1, ay1 = lx - LV_R, ly + offset * 6
                ax2, ay2 = ix + IND_W, iy + IND_H / 2
            elif x_frac > 0.7:
                ix = lx + 60
                iy = ly + offset * spacing - IND_H / 2
                ax1, ay1 = lx + LV_R, ly + offset * 6
                ax2, ay2 = ix, iy + IND_H / 2
            elif y_frac < 0.5:
                ix = lx + offset * (IND_W + 10) - IND_W / 2
                iy = ly - 75
                ax1, ay1 = lx + offset * 8, ly - LV_R
                ax2, ay2 = ix + IND_W / 2, iy + IND_H
            else:
                ix = lx + offset * (IND_W + 10) - IND_W / 2
                iy = ly + 50
                ax1, ay1 = lx + offset * 8, ly + LV_R
                ax2, ay2 = ix + IND_W / 2, iy

            els.append(
                f'<line x1="{ax1:.0f}" y1="{ay1:.0f}" x2="{ax2:.0f}" y2="{ay2:.0f}" '
                f'stroke="#94a3b8" stroke-width="1.5" marker-end="url(#arr)"/>'
            )
            lmx, lmy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
            els.append(
                f'<text x="{lmx:.0f}" y="{lmy - 4:.0f}" text-anchor="middle" '
                f'font-size="10" fill="#64748b">{load:.2f}</text>'
            )
            els.append(
                f'<rect x="{ix:.0f}" y="{iy:.0f}" width="{IND_W}" height="{IND_H}" '
                f'rx="4" fill="white" stroke="#94a3b8" stroke-width="1.5"/>'
            )
            els.append(
                f'<text x="{ix + IND_W / 2:.0f}" y="{iy + IND_H / 2 + 5:.0f}" '
                f'text-anchor="middle" font-size="12" fill="#374151">{ind}</text>'
            )

    for lv in model['outer']:
        lx, ly = sp(lv)
        els.append(
            f'<circle cx="{lx}" cy="{ly}" r="{LV_R}" '
            f'fill="#eff6ff" stroke="#3b82f6" stroke-width="2.5"/>'
        )
        els.append(
            f'<text x="{lx}" y="{ly + 5}" text-anchor="middle" '
            f'font-size="14" fill="#1e40af" font-weight="bold">{lv}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'style="background:#f8fafc;border-radius:8px;max-width:100%">\n'
        + '\n'.join(els) + '\n</svg>'
    )


CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f1f5f9; color: #1e293b; padding: 20px; }
h1 { font-size: 1.6rem; color: #1e40af; margin-bottom: 4px; }
.run-title { display:inline-block; background:#1e40af; color:#fff; font-weight:600;
             font-size:0.8rem; letter-spacing:.03em; text-transform:uppercase;
             padding:4px 12px; border-radius:999px; margin:4px 0 10px; }
.sub { color: #64748b; font-size: 0.85rem; margin-bottom: 22px; }
.card { background: white; border-radius: 10px; padding: 20px;
        box-shadow: 0 1px 4px rgba(0,0,0,.07); margin-bottom: 16px; }
.card h2 { font-size: 1rem; color: #374151; margin-bottom: 14px;
           border-bottom: 2px solid #e0f2fe; padding-bottom: 6px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }
.tbl { width: 100%; border-collapse: collapse; font-size: 0.81rem; }
.tbl th { background: #f0f9ff; color: #1e40af; text-align: left;
          padding: 7px 10px; font-weight: 600; }
.tbl td { padding: 6px 10px; border-bottom: 1px solid #f1f5f9; }
.tbl tr:hover td { background: #fafafa; }
.stat-box { display:flex; flex-direction:column; align-items:center;
            padding: 12px 18px; border: 1px solid #e2e8f0; border-radius: 8px;
            flex: 1; }
.stat-val { font-size: 1.4rem; font-weight: 700; color: #1e40af; }
.stat-label { font-size: 0.72rem; color: #94a3b8; margin-top: 2px; text-align:center; }
.stat-row { display: flex; gap: 12px; flex-wrap: wrap; }
.sig { color: #059669; font-weight: 600; }
.ns  { color: #ef4444; }
details summary { cursor: pointer; list-style: none; }
details summary h2 { display: inline; }
details summary::after { content: ' ▾'; font-size:.8rem; color:#94a3b8; }
details[open] summary::after { content: ' ▴'; }
.ov { overflow-x: auto; }
.legend { font-size:.72rem; color:#94a3b8; margin-top:8px; }

/* ── diagram resizable container ── */
#diagram-wrap {
  resize: both;
  overflow: hidden;
  width: 100%;
  height: calc(100vh - 180px);
  min-width: 300px;
  min-height: 200px;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  position: relative;
  box-sizing: border-box;
}
.diag-toolbar { display:flex; gap:8px; align-items:center; margin-bottom:8px; flex-wrap:wrap; }

/* ── table toolbar buttons ── */
.tbl-toolbar { display:flex; gap:6px; margin-bottom:6px; align-items:center; flex-wrap:wrap; }
.btn-tool {
  font-size: .72rem; padding: 3px 9px;
  border: 1px solid #e2e8f0; border-radius: 4px;
  background: white; cursor: pointer; color: #374151;
  transition: background .15s, border-color .15s, color .15s;
  user-select: none;
}
.btn-tool:hover { background:#eff6ff; border-color:#3b82f6; color:#1d4ed8; }
.btn-tool.dl:hover { background:#f0fdf4; border-color:#059669; color:#047857; }
.btn-tool.active { background:#dbeafe; border-color:#3b82f6; color:#1d4ed8; font-weight:600; }
.btn-tool.ok { background:#f0fdf4; border-color:#059669; color:#047857; }
"""


def _pv_table(pvalues_df):
    rows = []
    for _, r in pvalues_df.iterrows():
        p = r['p']
        p_str = fmt_p(p)
        sig = sig_stars(p)
        cls = 'sig' if sig not in ('ns', '—') else 'ns'
        t_str = f"{r['t']:.4f}" if not np.isnan(r['t']) else '—'
        ci = (f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]"
              if not np.isnan(r['ci_lo']) else '—')
        hyp = r['hypothesis'] or '—'
        rows.append(
            f'<tr>'
            f'<td class="{cls}">{hyp}</td>'
            f'<td class="{cls}">{r["path"]}</td>'
            f'<td>{r["type"]}</td>'
            f'<td>{r["estimate"]:.4f}</td>'
            f'<td>{t_str}</td>'
            f'<td>{p_str}</td>'
            f'<td class="{cls}">{sig}</td>'
            f'<td>{ci}</td>'
            f'</tr>'
        )
    hdr = ('<tr><th>Hyp</th><th>Path</th><th>Type</th>'
           '<th>Estimate</th><th>t-stat</th><th>p-value</th>'
           '<th>Sig</th><th>95% CI</th></tr>')
    return f'<table class="tbl"><thead>{hdr}</thead><tbody>{"".join(rows)}</tbody></table>'


def compute_descriptive_stats(df, model, item_groups, meta_df=None):
    """
    Build HTML snippets for:
      1. Respondent profile from meta_df (demographics)
      2. Per-item Likert descriptive statistics (mean, std, response distribution)
    Returns a combined HTML string ready to embed in the report.
    """
    df_u = df.copy()
    df_u.columns = df_u.columns.str.upper()
    ind_labels = model.get('indicator_labels', {})
    lv_labels  = model.get('labels', {})

    # ── 1. Demographics ────────────────────────────────────────────────────────
    demo_html = ''
    if meta_df is not None:
        # Map raw column names to short display names
        cat_cols = {
            'Jenis Kelamin':         'Jenis Kelamin (Sex)',
            'Pendidikan Terakhir':   'Pendidikan Terakhir (Education)',
            'Pangkat':               'Pangkat (Rank)',
            'Status Perkawinan':     'Status Perkawinan (Marital Status)',
        }
        num_cols = {
            'Usia Bapak/Ibu saat ini (Tahun)':         'Usia (Age, years)',
            'Masa Kerja Bapak/Ibu saat ini (Tahun)':   'Masa Kerja (Tenure, years)',
        }

        n_total = len(meta_df)
        cat_tables = []
        for raw_col, display in cat_cols.items():
            if raw_col not in meta_df.columns:
                continue
            # Normalise whitespace and case for grouping
            s = meta_df[raw_col].astype(str).str.strip().str.title()
            vc = s.value_counts()
            rows_html = ''
            for val, cnt in vc.items():
                pct = 100 * cnt / n_total
                rows_html += (
                    f'<tr><td>{val}</td>'
                    f'<td style="text-align:right">{cnt}</td>'
                    f'<td style="text-align:right">{pct:.1f}%</td></tr>'
                )
            cat_tables.append(f'''
<div style="flex:1;min-width:200px">
  <h3 style="font-size:.85rem;color:#374151;margin-bottom:6px">{display}</h3>
  <table class="tbl">
    <thead><tr><th>Kategori</th><th style="text-align:right">n</th><th style="text-align:right">%</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</div>''')

        num_rows_html = ''
        for raw_col, display in num_cols.items():
            if raw_col not in meta_df.columns:
                continue
            s = pd.to_numeric(meta_df[raw_col], errors='coerce').dropna()
            # Remove obvious entry errors (years < 1 or > 80 for age, > 60 for tenure)
            if 'Usia' in raw_col:
                s = s[(s >= 17) & (s <= 75)]
            else:
                s = s[(s >= 0) & (s <= 55)]
            num_rows_html += (
                f'<tr><td>{display}</td>'
                f'<td style="text-align:right">{len(s)}</td>'
                f'<td style="text-align:right">{s.mean():.1f}</td>'
                f'<td style="text-align:right">{s.median():.1f}</td>'
                f'<td style="text-align:right">{s.std():.1f}</td>'
                f'<td style="text-align:right">{int(s.min())}</td>'
                f'<td style="text-align:right">{int(s.max())}</td></tr>'
            )
        num_table = ''
        if num_rows_html:
            num_table = f'''
<div style="margin-top:14px">
  <h3 style="font-size:.85rem;color:#374151;margin-bottom:6px">Numerik</h3>
  <table class="tbl">
    <thead><tr>
      <th>Variabel</th><th style="text-align:right">n*</th>
      <th style="text-align:right">Mean</th><th style="text-align:right">Median</th>
      <th style="text-align:right">SD</th>
      <th style="text-align:right">Min</th><th style="text-align:right">Max</th>
    </tr></thead>
    <tbody>{num_rows_html}</tbody>
  </table>
  <p class="legend">* outlier entries excluded from numeric summaries</p>
</div>'''

        demo_html = f'''
<div class="card">
  <h2>Profil Responden (N = {n_total})</h2>
  <div style="display:flex;gap:16px;flex-wrap:wrap">
    {''.join(cat_tables)}
  </div>
  {num_table}
</div>'''

    # ── 2. Item-level descriptive statistics ───────────────────────────────────
    # Columns 0-7 hold plain sortable values (text/numbers); 8-12 (Likert % distribution)
    # contain composite HTML and are left unsortable.
    _sortable_cols = ['Item', 'Indikator', 'LV', 'N', 'Mean', 'SD', 'Min', 'Max']
    _sort_th = ''.join(
        f'<th style="{"text-align:right;" if i >= 3 else ""}cursor:pointer;user-select:none" '
        f'onclick="sortItemsTable(this,{i})" data-col="{i}">{name} '
        f'<span class="sort-arrow">&#8597;</span></th>'
        for i, name in enumerate(_sortable_cols)
    )
    header = (
        f'<tr>{_sort_th}'
        '<th style="text-align:right">1</th>'
        '<th style="text-align:right">2</th>'
        '<th style="text-align:right">3</th>'
        '<th style="text-align:right">4</th>'
        '<th style="text-align:right">5</th>'
        '</tr>'
    )
    item_rows = []
    row_idx = 0
    for lv, indicators in model['outer'].items():
        lv_label = lv_labels.get(lv, lv)
        lv_series = []
        lv_n_items = 0
        for ind in indicators:
            ind_u = ind.upper()
            ind_label = ind_labels.get(ind_u, ind_u)
            cols = item_groups.get(ind_u, [])
            cols = [c for c in cols if c in df_u.columns]
            lv_n_items += len(cols)
            # collect per-item stats for the indicator summary row
            ind_series = []
            for col in cols:
                s = pd.to_numeric(df_u[col], errors='coerce').dropna()
                lv_series.append(s)
                n   = len(s)
                mn  = s.mean()
                sd  = s.std()
                mn_ = s.min()
                mx  = s.max()
                vc  = s.value_counts()
                ind_series.append((s, vc, n))
                def _pct(v, _vc=vc, _n=n):
                    cnt = int(_vc.get(v, 0))
                    return f'{cnt}<br><span style="color:#94a3b8;font-size:.7rem">{100*cnt/_n:.0f}%</span>' if _n else '—'
                row_idx += 1
                item_rows.append(
                    f'<tr data-row="{row_idx}">'
                    f'<td style="font-weight:600">{col}</td>'
                    f'<td style="color:#475569">{ind_u} {ind_label}</td>'
                    f'<td style="color:#1e40af">{lv} {lv_label}</td>'
                    f'<td style="text-align:right">{n}</td>'
                    f'<td style="text-align:right">{mn:.2f}</td>'
                    f'<td style="text-align:right">{sd:.2f}</td>'
                    f'<td style="text-align:right">{int(mn_)}</td>'
                    f'<td style="text-align:right">{int(mx)}</td>'
                    f'<td style="text-align:right">{_pct(1)}</td>'
                    f'<td style="text-align:right">{_pct(2)}</td>'
                    f'<td style="text-align:right">{_pct(3)}</td>'
                    f'<td style="text-align:right">{_pct(4)}</td>'
                    f'<td style="text-align:right">{_pct(5)}</td>'
                    f'</tr>'
                )
            # indicator summary row (pooled across all items in this indicator)
            if ind_series:
                all_s = pd.concat([s for s, vc, n in ind_series])
                i_n   = len(all_s)
                i_mn  = all_s.mean()
                i_sd  = all_s.std()
                i_min = int(all_s.min())
                i_max = int(all_s.max())
                all_vc = all_s.value_counts()
                def _ind_pct(v, _vc=all_vc, _n=i_n):
                    cnt = int(_vc.get(v, 0))
                    return (
                        f'<b>{cnt}</b><br>'
                        f'<span style="color:#475569;font-size:.7rem">{100*cnt/_n:.1f}%</span>'
                    ) if _n else '—'
                n_items = len(cols)
                row_idx += 1
                item_rows.append(
                    f'<tr data-row="{row_idx}" style="background:#f0f4ff;border-top:2px solid #c7d2fe">'
                    f'<td style="font-weight:700;color:#1e40af;font-size:.8rem">'
                    f'&#x21b3; Rata-rata {ind_u}<br>'
                    f'<span style="font-weight:400;color:#64748b;font-size:.7rem">({n_items} item)</span></td>'
                    f'<td style="color:#1e40af;font-weight:600">{ind_u} {ind_label}</td>'
                    f'<td style="color:#1e40af">{lv} {lv_label}</td>'
                    f'<td style="text-align:right;font-weight:700">{i_n // n_items if n_items else i_n}</td>'
                    f'<td style="text-align:right;font-weight:700">{i_mn:.2f}</td>'
                    f'<td style="text-align:right;font-weight:700">{i_sd:.2f}</td>'
                    f'<td style="text-align:right">{i_min}</td>'
                    f'<td style="text-align:right">{i_max}</td>'
                    f'<td style="text-align:right">{_ind_pct(1)}</td>'
                    f'<td style="text-align:right">{_ind_pct(2)}</td>'
                    f'<td style="text-align:right">{_ind_pct(3)}</td>'
                    f'<td style="text-align:right">{_ind_pct(4)}</td>'
                    f'<td style="text-align:right">{_ind_pct(5)}</td>'
                    f'</tr>'
                )

        # variable (LV) summary row (pooled across all items of all its indicators)
        if lv_series:
            all_s = pd.concat(lv_series)
            v_n   = len(all_s)
            v_mn  = all_s.mean()
            v_sd  = all_s.std()
            v_min = int(all_s.min())
            v_max = int(all_s.max())
            v_vc  = all_s.value_counts()
            def _lv_pct(v, _vc=v_vc, _n=v_n):
                cnt = int(_vc.get(v, 0))
                return (
                    f'<b>{cnt}</b><br>'
                    f'<span style="color:#1e3a8a;font-size:.7rem">{100*cnt/_n:.1f}%</span>'
                ) if _n else '—'
            n_indicators = len(indicators)
            row_idx += 1
            item_rows.append(
                f'<tr data-row="{row_idx}" style="background:#dbeafe;border-top:3px solid #3b82f6;border-bottom:3px solid #3b82f6">'
                f'<td style="font-weight:800;color:#1e3a8a;font-size:.82rem">'
                f'&#x21d2; Rata-rata {lv}<br>'
                f'<span style="font-weight:400;color:#475569;font-size:.7rem">'
                f'({n_indicators} indikator, {lv_n_items} item)</span></td>'
                f'<td style="color:#1e3a8a">&mdash;</td>'
                f'<td style="color:#1e3a8a;font-weight:800">{lv} {lv_label}</td>'
                f'<td style="text-align:right;font-weight:800">{v_n // lv_n_items if lv_n_items else v_n}</td>'
                f'<td style="text-align:right;font-weight:800">{v_mn:.2f}</td>'
                f'<td style="text-align:right;font-weight:800">{v_sd:.2f}</td>'
                f'<td style="text-align:right">{v_min}</td>'
                f'<td style="text-align:right">{v_max}</td>'
                f'<td style="text-align:right">{_lv_pct(1)}</td>'
                f'<td style="text-align:right">{_lv_pct(2)}</td>'
                f'<td style="text-align:right">{_lv_pct(3)}</td>'
                f'<td style="text-align:right">{_lv_pct(4)}</td>'
                f'<td style="text-align:right">{_lv_pct(5)}</td>'
                f'</tr>'
            )

    items_table_html = (
        f'<table class="tbl" id="items-desc-tbl"><thead>{header}</thead>'
        f'<tbody id="items-desc-body">{"".join(item_rows)}</tbody></table>'
    )

    item_desc_html = f'''
<div class="card">
  <details open><summary><h2>Statistik Deskriptif Item (Rata-rata &amp; Distribusi Respons)</h2></summary>
  <p class="legend" style="margin:6px 0 8px">
    Kolom 1–5 menunjukkan jumlah responden dan persentase yang memilih nilai tersebut pada skala Likert.
    Klik judul kolom (mis. <strong>Mean</strong>) untuk mengurutkan &mdash; berguna untuk melihat
    rata-rata tertinggi/terendah. Gunakan tombol di bawah untuk mengembalikan ke urutan
    pengelompokan asli (Item &rarr; Indikator &rarr; Variabel).
  </p>
  <div class="tbl-toolbar">
    <button type="button" class="btn-tool" onclick="resetItemsTable()">&#8634; Kembalikan urutan kelompok</button>
  </div>
  <div class="ov" style="margin-top:4px">{items_table_html}</div>
  </details>
</div>'''

    return demo_html + item_desc_html


def generate_html(model, df_raw, measure, b_measure, items_measure,
                  cr, ave, pvalues_df, layout, bootstrap_n, outdir,
                  desc_html='', run_title=''):

    diagram = build_diagram_html(model, measure, pvalues_df, layout, cr, ave)

    outer_df = measure.outer_model().round(4)
    cross_df = measure.crossloadings().round(4)
    udim_df = measure.unidimensionality().round(4)
    inner_sum = measure.inner_summary().round(4)
    effects_full = measure.effects().round(4)
    boot_te = b_measure.bootstrap().total_effects().round(4)
    boot_load = b_measure.bootstrap().loading().round(4)

    cr_df = pd.DataFrame({'CR': cr, 'AVE': ave}).round(4)
    cr_df.index.name = 'LV'

    gof = measure.goodness_of_fit()
    q2 = 1 - np.prod([1 - r for r in inner_sum['r_squared'] if r > 0])

    items_section = ''
    if items_measure is not None:
        items_df = items_measure.outer_model().round(4)
        items_section = f'''
<div class="card">
  <details><summary><h2>Per-Item Outer Loadings</h2></summary>
  <div class="ov" style="margin-top:12px">{df_to_html(items_df)}</div>
  </details>
</div>'''

    n_obs = len(df_raw)
    lv_list = ', '.join(model['outer'].keys())

    # Raw data section (sortable, closed by default)
    raw_cols = list(df_raw.columns)
    raw_th = ''.join(
        f'<th onclick="sortRawTable(this)" style="cursor:pointer;user-select:none" data-col="{i}">'
        f'{col} <span class="sort-arrow">&#8597;</span></th>'
        for i, col in enumerate(raw_cols)
    )
    raw_rows_html = ''
    for row_vals in df_raw.itertuples(index=False):
        cells = ''.join(f'<td style="text-align:right">{v}</td>' for v in row_vals)
        raw_rows_html += f'<tr>{cells}</tr>'
    raw_data_section = f'''
<div class="card">
  <details><summary><h2>Data Mentah (Raw Data, N={n_obs})</h2></summary>
  <p class="legend" style="margin:6px 0 8px">Klik judul kolom untuk mengurutkan. Kolom: {len(raw_cols)} &nbsp;|&nbsp; Baris: {n_obs}</p>
  <div class="ov" style="margin-top:4px">
    <table class="tbl" id="raw-data-tbl">
      <thead><tr>{raw_th}</tr></thead>
      <tbody id="raw-data-body">{raw_rows_html}</tbody>
    </table>
  </div>
  </details>
</div>'''

    title_suffix = f' — {run_title}' if run_title else ''
    run_banner = f'<p class="run-title">{run_title}</p>' if run_title else ''

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PLS-SEM Report{title_suffix}</title>
<style>{CSS}</style>
</head>
<body>

<h1>PLS-SEM Analysis Report</h1>
{run_banner}
<p class="sub">
  Bootstrap iterations: {bootstrap_n} &nbsp;|&nbsp;
  N = {n_obs} observations &nbsp;|&nbsp;
  Latent variables: {lv_list}
</p>

<div class="card">
  <h2>Structural Model Diagram</h2>
  <div class="diag-toolbar">
    <button class="btn-tool" id="btn-fit-vp" onclick="toggleFitViewport()">&#8596; Fit Viewport Width</button>
    <button class="btn-tool" onclick="resetDiagramSize()">&#10562; Reset Size</button>
    <span style="display:inline-flex;align-items:center;gap:4px">
      <button class="btn-tool" onclick="diagFontSize(-1)" title="Decrease font size" style="font-weight:700;padding:3px 8px">A&#8722;</button>
      <span id="btn-font-size-lbl" style="font-size:.72rem;color:#64748b;min-width:32px;text-align:center">100%</span>
      <button class="btn-tool" onclick="diagFontSize(+1)" title="Increase font size" style="font-weight:700;padding:3px 8px">A+</button>
    </span>
    <span style="display:inline-flex;align-items:center;gap:4px;margin-left:4px">
      <button class="btn-tool dl" onclick="downloadDiagram('png',false)" title="Download PNG in full colour">&#11015; PNG Color</button>
      <button class="btn-tool dl" onclick="downloadDiagram('png',true)"  title="Download PNG in black &amp; white">&#11015; PNG B&amp;W</button>
      <button class="btn-tool dl" onclick="downloadDiagram('svg',false)" title="Download SVG vector (colour)">&#11015; SVG Color</button>
      <button class="btn-tool dl" onclick="downloadDiagram('svg',true)"  title="Download SVG vector (black &amp; white)">&#11015; SVG B&amp;W</button>
    </span>
    <span style="font-size:.72rem;color:#94a3b8">Drag the &#8600; corner to resize in any direction</span>
  </div>
  <div id="diagram-wrap">{diagram}</div>
  <p class="legend">
    Drag any node to rearrange &nbsp;|&nbsp; Click a node to inspect its statistics &nbsp;|&nbsp;
    &#128274; badge on LV toggles group drag &nbsp;|&nbsp;
    Hover any arrow for value popup &nbsp;|&nbsp;
    Solid arrows: direct paths (green = sig. p&lt;0.05, red = ns) &nbsp;|&nbsp;
    Dashed arrows: indirect/mediation (blue = sig. p&lt;0.05, red = ns) &nbsp;|&nbsp; Numbers on outer arrows: loadings &nbsp;|&nbsp;
    Use &#8596; button or drag &#8600; corner to resize
  </p>
</div>
<div id="line-tip" style="display:none;position:fixed;pointer-events:none;
  background:white;border:1px solid #e2e8f0;border-radius:9px;
  padding:10px 14px;font-size:0.77rem;z-index:9999;
  box-shadow:0 4px 16px rgba(0,0,0,.14);min-width:170px;max-width:240px;
  transition:opacity .08s"></div>

{desc_html}

<div class="grid3">
  <div class="card">
    <h2>Model Fit</h2>
    <div class="stat-row">
      <div class="stat-box">
        <span class="stat-val">{gof:.4f}</span>
        <span class="stat-label">Goodness of Fit</span>
      </div>
      <div class="stat-box">
        <span class="stat-val">{q2:.4f}</span>
        <span class="stat-label">Q² (Predictive Rel.)</span>
      </div>
    </div>
  </div>
  <div class="card">
    <h2>R² Summary</h2>
    {df_to_html(inner_sum[['type','r_squared','r_squared_adj']])}
  </div>
  <div class="card">
    <h2>Composite Reliability &amp; AVE</h2>
    {df_to_html(cr_df)}
  </div>
</div>

<div class="card">
  <h2>Hypothesis Testing (Direct &amp; Indirect Effects)</h2>
  <div class="ov">{_pv_table(pvalues_df)}</div>
</div>

<div class="grid2">
  <div class="card">
    <h2>Outer Loadings (Averaged Indicators)</h2>
    <div class="ov">{df_to_html(outer_df)}</div>
  </div>
  <div class="card">
    <h2>Unidimensionality</h2>
    {df_to_html(udim_df)}
    <h2 style="margin-top:16px">Full Effects (Direct / Indirect / Total)</h2>
    {df_to_html(effects_full)}
  </div>
</div>

<div class="card">
  <details><summary><h2>Cross-Loadings</h2></summary>
  <div class="ov" style="margin-top:12px">{df_to_html(cross_df)}</div>
  </details>
</div>

<div class="card">
  <details><summary><h2>Bootstrap — Outer Loadings</h2></summary>
  <div class="ov" style="margin-top:12px">{df_to_html(boot_load)}</div>
  </details>
</div>

<div class="card">
  <details><summary><h2>Bootstrap — Total Effects</h2></summary>
  <div class="ov" style="margin-top:12px">{df_to_html(boot_te)}</div>
  </details>
</div>

<div class="card">
  <details><summary><h2>Inner Model Full Summary</h2></summary>
  <div class="ov" style="margin-top:12px">{df_to_html(inner_sum)}</div>
  </details>
</div>

{items_section}

{raw_data_section}

<p class="legend" style="text-align:center;margin-top:8px">
  Generated by plscl.py
</p>

<script>
/* ════ DIAGRAM RESIZE CONTROLS ════ */
var _fitVP = false;
function toggleFitViewport() {{
  _fitVP = !_fitVP;
  var wrap = document.getElementById('diagram-wrap');
  var btn  = document.getElementById('btn-fit-vp');
  if (_fitVP) {{
    wrap.style.width = (window.innerWidth - 80) + 'px';
    btn.classList.add('active');
    btn.textContent = '↔ Fitted to Viewport';
  }} else {{
    wrap.style.width = '100%';
    btn.classList.remove('active');
    btn.textContent = '↔ Fit Viewport Width';
  }}
}}
function resetDiagramSize() {{
  _fitVP = false;
  var wrap = document.getElementById('diagram-wrap');
  var btn  = document.getElementById('btn-fit-vp');
  wrap.style.width  = '100%';
  wrap.style.height = 'calc(100vh - 180px)';
  btn.classList.remove('active');
  btn.textContent = '↔ Fit Viewport Width';
}}
/* ── diagram font size controls ── */
function diagFontSize(delta) {{
  if (typeof window._diagSetFsc !== 'function') return;
  var next = Math.max(0.4, Math.min(3.0, (window._diagGetFsc()||1.0) + delta * 0.12));
  window._diagSetFsc(next);
  document.getElementById('btn-font-size-lbl').textContent = Math.round(next*100) + '%';
}}

/* ── diagram download (PNG or SVG, colour or B&W) ── */
function _svgToBW(s) {{
  /* Map each UI colour to a greyscale equivalent.
     Significant paths → near-black; NS paths → medium grey;
     fills/backgrounds → white; borders/indicators → light grey. */
  return s
    .replace(/#059669/gi, '#000000')   /* green  sig direct  → black        */
    .replace(/#2563eb/gi, '#111111')   /* blue   sig indirect → near-black   */
    .replace(/#3b82f6/gi, '#444444')   /* blue   LV stroke    → dark grey    */
    .replace(/#1e40af/gi, '#000000')   /* dk-blue LV label    → black        */
    .replace(/#1d4ed8/gi, '#000000')   /* selected blue       → black        */
    .replace(/#ef4444/gi, '#888888')   /* red    ns paths     → mid grey     */
    .replace(/#dc2626/gi, '#888888')   /* red    ns variant   → mid grey     */
    .replace(/#374151/gi, '#000000')   /* indicator text      → black        */
    .replace(/#64748b/gi, '#555555')   /* loading labels      → dk grey      */
    .replace(/#94a3b8/gi, '#aaaaaa')   /* indicator arrows    → lt grey      */
    .replace(/#6b7280/gi, '#888888')   /* lock badge text     → mid grey     */
    .replace(/#eff6ff/gi, '#ffffff')   /* LV circle fill      → white        */
    .replace(/#dbeafe/gi, '#eeeeee')   /* locked badge fill   → near-white   */
    .replace(/#f1f5f9/gi, '#f5f5f5')   /* free badge fill     → near-white   */
    .replace(/#f8fafc/gi, '#ffffff')   /* SVG background      → white        */
    .replace(/#e2e8f0/gi, '#cccccc')   /* light borders       → lt grey      */
    .replace(/#cbd5e1/gi, '#cccccc')   /* badge border        → lt grey      */
    .replace(/fill="#555"/gi,   'fill="#000000"')
    .replace(/stroke="#555"/gi, 'stroke="#000000"');
}}

function downloadDiagram(fmt, bw) {{
  var svgEl  = document.getElementById('diagram-svg');
  var vb     = svgEl.viewBox.baseVal;            /* 0 0 W H                 */
  var clone  = svgEl.cloneNode(true);            /* deep clone, current state */

  /* inject a white background rect so PNG has a solid background */
  var bg = document.createElementNS('http://www.w3.org/2000/svg','rect');
  bg.setAttribute('x','0'); bg.setAttribute('y','0');
  bg.setAttribute('width', vb.width); bg.setAttribute('height', vb.height);
  bg.setAttribute('fill','white');
  clone.insertBefore(bg, clone.firstChild);

  /* set explicit pixel dimensions (needed for canvas rasterisation) */
  clone.setAttribute('width',  vb.width);
  clone.setAttribute('height', vb.height);

  var svgStr = new XMLSerializer().serializeToString(clone);
  if (bw) svgStr = _svgToBW(svgStr);

  if (fmt === 'svg') {{
    /* ── SVG vector download ── */
    svgStr = '<?xml version="1.0" encoding="UTF-8"?>' + svgStr;
    var blob = new Blob([svgStr], {{type:'image/svg+xml;charset=utf-8'}});
    var a = document.createElement('a');
    a.download = bw ? 'diagram-bw.svg' : 'diagram-color.svg';
    a.href = URL.createObjectURL(blob);
    a.click();
    setTimeout(function(){{ URL.revokeObjectURL(a.href); }}, 5000);
    return;
  }}

  /* ── PNG raster download (2× for high-DPI / print quality) ── */
  var sc   = 2;
  var blob = new Blob([svgStr], {{type:'image/svg+xml;charset=utf-8'}});
  var url  = URL.createObjectURL(blob);
  var img  = new Image();
  img.onload = function() {{
    var cv  = document.createElement('canvas');
    cv.width  = vb.width  * sc;
    cv.height = vb.height * sc;
    var ctx = cv.getContext('2d');
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, 0, 0, cv.width, cv.height);
    URL.revokeObjectURL(url);
    var a = document.createElement('a');
    a.download = bw ? 'diagram-bw.png' : 'diagram-color.png';
    a.href = cv.toDataURL('image/png');
    a.click();
  }};
  img.onerror = function() {{
    URL.revokeObjectURL(url);
    alert('PNG export failed in this browser.\\nTry the SVG buttons instead — SVG opens in any browser and can be saved from there.');
  }};
  img.src = url;
}}

document.getElementById('diagram-wrap').addEventListener('mouseup', function() {{
  _fitVP = false;
  var btn = document.getElementById('btn-fit-vp');
  btn.classList.remove('active');
  btn.textContent = '↔ Fit Viewport Width';
}});

/* ════ TABLE UTILITIES ════ */
function _cellText(c) {{
  // Collapse <br>/wrapped multi-line cell content (e.g. "71\\n36.0%") into a single
  // line — TSV/CSV have no row-spanning-cell concept, so an embedded newline gets
  // read by spreadsheet apps as a new row, shifting every following column.
  return c.innerText.trim().replace(/\\s*[\\r\\n]+\\s*/g, ' ');
}}
function _tableToTSV(tbl) {{
  var rows = tbl.querySelectorAll('tr');
  var lines = [];
  rows.forEach(function(row) {{
    var cells = row.querySelectorAll('th, td');
    var parts = [];
    cells.forEach(function(c) {{ parts.push(_cellText(c)); }});
    lines.push(parts.join('\\t'));
  }});
  return lines.join('\\n');
}}
function _tableToCSV(tbl) {{
  var rows = tbl.querySelectorAll('tr');
  var lines = [];
  rows.forEach(function(row) {{
    var cells = row.querySelectorAll('th, td');
    var parts = [];
    cells.forEach(function(c) {{
      var v = _cellText(c).replace(/"/g, '""');
      parts.push('"' + v + '"');
    }});
    lines.push(parts.join(','));
  }});
  return lines.join('\\n');
}}
function copyTableTSV(btn, tbl) {{
  var text = _tableToTSV(tbl);
  var doFlash = function() {{
    var orig = btn.textContent;
    btn.textContent = '✓ Copied!';
    btn.classList.add('ok');
    setTimeout(function() {{ btn.textContent = orig; btn.classList.remove('ok'); }}, 1600);
  }};
  if (navigator.clipboard) {{
    navigator.clipboard.writeText(text).then(doFlash).catch(function() {{
      var ta = document.createElement('textarea');
      ta.value = text; ta.style.position='fixed'; ta.style.opacity='0';
      document.body.appendChild(ta); ta.select(); document.execCommand('copy');
      document.body.removeChild(ta); doFlash();
    }});
  }} else {{
    var ta = document.createElement('textarea');
    ta.value = text; ta.style.position='fixed'; ta.style.opacity='0';
    document.body.appendChild(ta); ta.select(); document.execCommand('copy');
    document.body.removeChild(ta); doFlash();
  }}
}}
function downloadTableCSV(tbl, filename) {{
  var csv = '\\uFEFF' + _tableToCSV(tbl);
  var blob = new Blob([csv], {{type: 'text/csv;charset=utf-8;'}});
  var url  = URL.createObjectURL(blob);
  var a    = document.createElement('a');
  a.href = url; a.download = filename + '.csv';
  document.body.appendChild(a); a.click();
  setTimeout(function() {{ document.body.removeChild(a); URL.revokeObjectURL(url); }}, 200);
}}
function _safeSlug(str) {{
  return str.replace(/[^a-z0-9]+/gi, '_').replace(/^_|_$/g,'').toLowerCase() || 'table';
}}

/* ════ RAW DATA TABLE SORT ════ */
var _rawSortCol = -1, _rawSortAsc = true;
function sortRawTable(th) {{
  var col = parseInt(th.getAttribute('data-col'));
  if (_rawSortCol === col) {{ _rawSortAsc = !_rawSortAsc; }} else {{ _rawSortAsc = true; }}
  _rawSortCol = col;
  var tbody = document.getElementById('raw-data-body');
  var rows = Array.from(tbody.querySelectorAll('tr'));
  rows.sort(function(a, b) {{
    var av = a.cells[col] ? a.cells[col].textContent.trim() : '';
    var bv = b.cells[col] ? b.cells[col].textContent.trim() : '';
    var an = parseFloat(av), bn = parseFloat(bv);
    var cmp = (!isNaN(an) && !isNaN(bn)) ? (an - bn) : av.localeCompare(bv);
    return _rawSortAsc ? cmp : -cmp;
  }});
  rows.forEach(function(r) {{ tbody.appendChild(r); }});
  document.querySelectorAll('#raw-data-tbl th .sort-arrow').forEach(function(s) {{ s.innerHTML = '&#8597;'; }});
  th.querySelector('.sort-arrow').innerHTML = _rawSortAsc ? '&#8593;' : '&#8595;';
}}

/* ── Statistik Deskriptif Item: sortable (e.g. by Mean) with reset to grouped order ── */
var _itemsSortCol = -1, _itemsSortAsc = true;
function sortItemsTable(th, col) {{
  if (_itemsSortCol === col) {{ _itemsSortAsc = !_itemsSortAsc; }} else {{ _itemsSortAsc = true; }}
  _itemsSortCol = col;
  var tbody = document.getElementById('items-desc-body');
  var rows = Array.from(tbody.querySelectorAll('tr'));
  rows.sort(function(a, b) {{
    var av = a.cells[col] ? a.cells[col].textContent.trim() : '';
    var bv = b.cells[col] ? b.cells[col].textContent.trim() : '';
    var an = parseFloat(av), bn = parseFloat(bv);
    var cmp = (!isNaN(an) && !isNaN(bn)) ? (an - bn) : av.localeCompare(bv);
    return _itemsSortAsc ? cmp : -cmp;
  }});
  rows.forEach(function(r) {{ tbody.appendChild(r); }});
  document.querySelectorAll('#items-desc-tbl th .sort-arrow').forEach(function(s) {{ s.innerHTML = '&#8597;'; }});
  th.querySelector('.sort-arrow').innerHTML = _itemsSortAsc ? '&#8593;' : '&#8595;';
}}
function resetItemsTable() {{
  _itemsSortCol = -1; _itemsSortAsc = true;
  var tbody = document.getElementById('items-desc-body');
  var rows = Array.from(tbody.querySelectorAll('tr'));
  rows.sort(function(a, b) {{ return (+a.dataset.row) - (+b.dataset.row); }});
  rows.forEach(function(r) {{ tbody.appendChild(r); }});
  document.querySelectorAll('#items-desc-tbl th .sort-arrow').forEach(function(s) {{ s.innerHTML = '&#8597;'; }});
}}

/* ════ AUTO-INJECT COPY + DOWNLOAD BUTTONS ════ */
document.addEventListener('DOMContentLoaded', function() {{
  var idx = 0;
  document.querySelectorAll('table.tbl, table.dataframe').forEach(function(tbl) {{
    idx++;
    var label = '';
    var node = tbl;
    outer: while (node && node !== document.body) {{
      var sib = node.previousElementSibling;
      while (sib) {{
        if (sib.tagName === 'H2') {{ label = sib.innerText.trim(); break outer; }}
        if (sib.tagName === 'SUMMARY') {{
          var h = sib.querySelector('h2');
          if (h) {{ label = h.innerText.trim(); break outer; }}
        }}
        sib = sib.previousElementSibling;
      }}
      if (node.classList && node.classList.contains('card')) {{
        var h2 = node.querySelector(':scope > h2');
        if (h2) {{ label = h2.innerText.trim(); break; }}
      }}
      node = node.parentElement;
    }}
    var slug = (label ? _safeSlug(label) : 'table') + '_' + idx;

    var tb = document.createElement('div');
    tb.className = 'tbl-toolbar';

    var btnCopy = document.createElement('button');
    btnCopy.className = 'btn-tool';
    btnCopy.title = 'Copy as tab-separated — paste into Excel or Word';
    btnCopy.innerHTML = '&#128203; Copy table';
    btnCopy.addEventListener('click', function() {{ copyTableTSV(btnCopy, tbl); }});

    var btnDl = document.createElement('button');
    btnDl.className = 'btn-tool dl';
    btnDl.title = 'Download as CSV file';
    btnDl.innerHTML = '&#8681; Download CSV';
    btnDl.addEventListener('click', function() {{ downloadTableCSV(tbl, slug); }});

    tb.appendChild(btnCopy);
    tb.appendChild(btnDl);

    var ovDiv = tbl.closest('.ov');
    var insertTarget = ovDiv ? ovDiv : tbl;
    insertTarget.parentElement.insertBefore(tb, insertTarget);
  }});
}});
</script>
</body>
</html>"""

    out_path = os.path.join(outdir, 'index.html')
    with open(out_path, 'w') as f:
        f.write(html)
    print(f'  Written: {out_path}')


# ── DOCX Report ────────────────────────────────────────────────────────────────
#
# output/report.docx mirrors index.html in A4 portrait, with one exception:
# the final section (Data Mentah / raw input data — the table actually fed
# into the model) is switched to A4 landscape since it has many columns.

def _docx_set_cell_bg(cell, hex_color):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), hex_color)
    cell._tc.get_or_add_tcPr().append(shd)


def _docx_repeat_header(row):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement('w:tblHeader')
    tblHeader.set(qn('w:val'), 'true')
    trPr.append(tblHeader)


def _df_to_docx_table(doc, df, index=True, index_label='', font_size=8, na_rep='—'):
    from docx.shared import Pt

    cols = ([index_label or (df.index.name or '')] if index else []) + [str(c) for c in df.columns]
    table = doc.add_table(rows=1, cols=len(cols))
    table.style = 'Table Grid'

    hdr_cells = table.rows[0].cells
    for i, c in enumerate(cols):
        hdr_cells[i].text = c
        _docx_set_cell_bg(hdr_cells[i], 'D9E1F2')
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(font_size)
    _docx_repeat_header(table.rows[0])

    for idx, row in df.iterrows():
        cells = table.add_row().cells
        vals = [str(idx)] if index else []
        for v in row.tolist():
            if isinstance(v, float) and np.isnan(v):
                vals.append(na_rep)
            elif isinstance(v, (float, np.floating)):
                vals.append(f'{v:.4f}')
            else:
                vals.append(str(v))
        for i, v in enumerate(vals):
            cells[i].text = v
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(font_size)
    return table


def _ensure_diagram_png(outdir):
    """Render output/latex/diagram.pdf to a PNG for embedding in the docx."""
    pdf_path = os.path.join(outdir, 'latex', 'diagram.pdf')
    if not os.path.isfile(pdf_path):
        return None
    png_prefix = os.path.join(outdir, 'latex', 'diagram')
    try:
        subprocess.run(
            ['pdftoppm', '-png', '-r', '150', '-singlefile', pdf_path, png_prefix],
            check=True, capture_output=True,
        )
        png_path = png_prefix + '.png'
        return png_path if os.path.isfile(png_path) else None
    except Exception as e:
        print(f'  WARNING: could not render diagram PNG ({e})')
        return None


def _build_item_desc_df(df, model, item_groups):
    """Plain (non-HTML) version of the per-item descriptive stats table."""
    df_u = df.copy()
    df_u.columns = df_u.columns.str.upper()
    ind_labels = model.get('indicator_labels', {})
    lv_labels = model.get('labels', {})

    def _pct_row(s):
        n = len(s)
        vc = s.value_counts()
        return {f'%{v}': (f'{100 * vc.get(v, 0) / n:.1f}' if n else '—') for v in range(1, 6)}

    rows = []
    for lv, indicators in model['outer'].items():
        lv_label = lv_labels.get(lv, lv)
        lv_series = []
        for ind in indicators:
            ind_u = ind.upper()
            ind_label = ind_labels.get(ind_u, ind_u)
            cols = [c for c in item_groups.get(ind_u, []) if c in df_u.columns]
            ind_series = []
            for col in cols:
                s = pd.to_numeric(df_u[col], errors='coerce').dropna()
                lv_series.append(s)
                ind_series.append(s)
                rows.append({
                    'Item': col, 'Indikator': f'{ind_u} {ind_label}', 'LV': f'{lv} {lv_label}',
                    'N': len(s), 'Mean': round(s.mean(), 2), 'SD': round(s.std(), 2),
                    'Min': int(s.min()), 'Max': int(s.max()), **_pct_row(s),
                })
            if ind_series:
                all_s = pd.concat(ind_series)
                rows.append({
                    'Item': f'↳ Rata-rata {ind_u}', 'Indikator': f'{ind_u} {ind_label}',
                    'LV': f'{lv} {lv_label}', 'N': len(all_s), 'Mean': round(all_s.mean(), 2),
                    'SD': round(all_s.std(), 2), 'Min': int(all_s.min()), 'Max': int(all_s.max()),
                    **_pct_row(all_s),
                })
        if lv_series:
            all_s = pd.concat(lv_series)
            rows.append({
                'Item': f'⇒ Rata-rata {lv}', 'Indikator': '—', 'LV': f'{lv} {lv_label}',
                'N': len(all_s), 'Mean': round(all_s.mean(), 2), 'SD': round(all_s.std(), 2),
                'Min': int(all_s.min()), 'Max': int(all_s.max()), **_pct_row(all_s),
            })

    return pd.DataFrame(rows)


def _add_demographics(doc, meta_df):
    cat_cols = {
        'Jenis Kelamin':       'Jenis Kelamin (Sex)',
        'Pendidikan Terakhir': 'Pendidikan Terakhir (Education)',
        'Pangkat':             'Pangkat (Rank)',
        'Status Perkawinan':   'Status Perkawinan (Marital Status)',
    }
    num_cols = {
        'Usia Bapak/Ibu saat ini (Tahun)':       'Usia (Age, years)',
        'Masa Kerja Bapak/Ibu saat ini (Tahun)': 'Masa Kerja (Tenure, years)',
    }
    n_total = len(meta_df)

    for raw_col, display in cat_cols.items():
        if raw_col not in meta_df.columns:
            continue
        s = meta_df[raw_col].astype(str).str.strip().str.title()
        vc = s.value_counts()
        cat_df = pd.DataFrame({'n': vc, '%': (100 * vc / n_total).round(1)})
        cat_df.index.name = 'Kategori'
        doc.add_heading(display, level=3)
        _df_to_docx_table(doc, cat_df, font_size=9)

    num_rows = []
    for raw_col, display in num_cols.items():
        if raw_col not in meta_df.columns:
            continue
        s = pd.to_numeric(meta_df[raw_col], errors='coerce').dropna()
        if 'Usia' in raw_col:
            s = s[(s >= 17) & (s <= 75)]
        else:
            s = s[(s >= 0) & (s <= 55)]
        num_rows.append({
            'Variabel': display, 'n*': len(s), 'Mean': round(s.mean(), 1),
            'Median': round(s.median(), 1), 'SD': round(s.std(), 1),
            'Min': int(s.min()), 'Max': int(s.max()),
        })
    if num_rows:
        doc.add_heading('Numerik', level=3)
        _df_to_docx_table(doc, pd.DataFrame(num_rows), index=False, font_size=9)
        doc.add_paragraph('* outlier entries excluded from numeric summaries').italic = True


def _add_pvalues_table(doc, pvalues_df):
    from docx.shared import Pt

    cols = ['Hyp', 'Path', 'Type', 'Estimate', 't-stat', 'p-value', 'Sig', '95% CI']
    table = doc.add_table(rows=1, cols=len(cols))
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    for i, c in enumerate(cols):
        hdr_cells[i].text = c
        _docx_set_cell_bg(hdr_cells[i], 'D9E1F2')
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(8)
    _docx_repeat_header(table.rows[0])

    for _, r in pvalues_df.iterrows():
        t_str = f"{r['t']:.4f}" if not np.isnan(r['t']) else '—'
        ci = (f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]"
              if not np.isnan(r['ci_lo']) else '—')
        vals = [
            r['hypothesis'] or '—', r['path'], r['type'], f"{r['estimate']:.4f}",
            t_str, fmt_p(r['p']), sig_stars(r['p']), ci,
        ]
        cells = table.add_row().cells
        for i, v in enumerate(vals):
            cells[i].text = str(v)
            for p in cells[i].paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    return table


def _add_raw_data_table(doc, df_raw, page_width_cm=27.0):
    from docx.shared import Cm, Pt

    cols = list(df_raw.columns)
    col_w = Cm(page_width_cm / len(cols))

    table = doc.add_table(rows=1, cols=len(cols))
    table.style = 'Table Grid'
    table.autofit = False

    hdr_cells = table.rows[0].cells
    for i, c in enumerate(cols):
        hdr_cells[i].text = str(c)
        hdr_cells[i].width = col_w
        _docx_set_cell_bg(hdr_cells[i], 'D9E1F2')
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.size = Pt(6)
    _docx_repeat_header(table.rows[0])

    for row_vals in df_raw.itertuples(index=False):
        cells = table.add_row().cells
        for i, v in enumerate(row_vals):
            cells[i].text = str(v)
            cells[i].width = col_w
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(6)

    for i in range(len(cols)):
        table.columns[i].width = col_w
    return table


def generate_docx(model, df_raw, measure, b_measure, items_measure,
                   cr, ave, pvalues_df, layout, bootstrap_n, outdir,
                   item_groups=None, meta_df=None, run_title=''):
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.section import WD_ORIENT, WD_SECTION

    doc = Document()
    doc.styles['Normal'].font.name = 'Calibri'
    doc.styles['Normal'].font.size = Pt(10)

    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for m in ('top_margin', 'bottom_margin', 'left_margin', 'right_margin'):
        setattr(sec, m, Cm(1.5))

    n_obs = len(df_raw)
    lv_list = ', '.join(model['outer'].keys())

    doc.add_heading('PLS-SEM Analysis Report', level=0)
    if run_title:
        doc.add_heading(run_title, level=2)
    doc.add_paragraph(
        f'Bootstrap iterations: {bootstrap_n}  |  N = {n_obs} observations  |  '
        f'Latent variables: {lv_list}'
    )

    # ── Structural Model Diagram ────────────────────────────────────────────
    doc.add_heading('Structural Model Diagram', level=1)
    diagram_png = _ensure_diagram_png(outdir)
    if diagram_png:
        doc.add_picture(diagram_png, width=Cm(18))
    else:
        doc.add_paragraph('(diagram image unavailable — compile latex/diagram.tex to PDF)')

    # ── Descriptive Statistics ───────────────────────────────────────────────
    if meta_df is not None:
        doc.add_heading(f'Profil Responden (N = {len(meta_df)})', level=1)
        _add_demographics(doc, meta_df)

    if item_groups is not None:
        doc.add_heading('Statistik Deskriptif Item (Rata-rata & Distribusi Respons)', level=1)
        item_desc_df = _build_item_desc_df(df_raw.rename(columns=str.upper), model, item_groups)
        _df_to_docx_table(doc, item_desc_df, index=False, font_size=6)

    # ── Model Fit / R² / CR & AVE ─────────────────────────────────────────────
    inner_sum = measure.inner_summary().round(4)
    gof = measure.goodness_of_fit()
    q2 = 1 - np.prod([1 - r for r in inner_sum['r_squared'] if r > 0])

    doc.add_heading('Model Fit', level=1)
    doc.add_paragraph(f'Goodness of Fit: {gof:.4f}')
    doc.add_paragraph(f'Q² (Predictive Relevance): {q2:.4f}')

    doc.add_heading('R² Summary', level=1)
    _df_to_docx_table(doc, inner_sum[['type', 'r_squared', 'r_squared_adj']], index_label='LV')

    cr_df = pd.DataFrame({'CR': cr, 'AVE': ave}).round(4)
    cr_df.index.name = 'LV'
    doc.add_heading('Composite Reliability & AVE', level=1)
    _df_to_docx_table(doc, cr_df)

    # ── Hypothesis Testing ────────────────────────────────────────────────────
    doc.add_heading('Hypothesis Testing (Direct & Indirect Effects)', level=1)
    _add_pvalues_table(doc, pvalues_df)

    # ── Outer Loadings / Unidimensionality / Full Effects ────────────────────
    doc.add_heading('Outer Loadings (Averaged Indicators)', level=1)
    _df_to_docx_table(doc, measure.outer_model().round(4))

    doc.add_heading('Unidimensionality', level=1)
    _df_to_docx_table(doc, measure.unidimensionality().round(4))

    doc.add_heading('Full Effects (Direct / Indirect / Total)', level=1)
    _df_to_docx_table(doc, measure.effects().round(4))

    # ── Cross-Loadings ─────────────────────────────────────────────────────────
    doc.add_heading('Cross-Loadings', level=1)
    _df_to_docx_table(doc, measure.crossloadings().round(4))

    # ── Bootstrap Tables ───────────────────────────────────────────────────────
    doc.add_heading('Bootstrap — Outer Loadings', level=1)
    _df_to_docx_table(doc, b_measure.bootstrap().loading().round(4), font_size=7)

    doc.add_heading('Bootstrap — Total Effects', level=1)
    _df_to_docx_table(doc, b_measure.bootstrap().total_effects().round(4), font_size=7)

    # ── Inner Model Full Summary ──────────────────────────────────────────────
    doc.add_heading('Inner Model Full Summary', level=1)
    _df_to_docx_table(doc, inner_sum, font_size=7)

    # ── Per-Item Outer Loadings ────────────────────────────────────────────────
    if items_measure is not None:
        doc.add_heading('Per-Item Outer Loadings', level=1)
        _df_to_docx_table(doc, items_measure.outer_model().round(4), font_size=7)

    # ── Raw Data (landscape A4) ────────────────────────────────────────────────
    land_sec = doc.add_section(WD_SECTION.NEW_PAGE)
    land_sec.orientation = WD_ORIENT.LANDSCAPE
    land_sec.page_width, land_sec.page_height = Cm(29.7), Cm(21)
    for m in ('top_margin', 'bottom_margin', 'left_margin', 'right_margin'):
        setattr(land_sec, m, Cm(1.0))

    doc.add_heading(f'Data Mentah (Raw Data, N={n_obs})', level=1)
    doc.add_paragraph(f'Kolom: {len(df_raw.columns)}  |  Baris: {n_obs}')
    _add_raw_data_table(doc, df_raw)

    out_path = os.path.join(outdir, 'report.docx')
    doc.save(out_path)
    print(f'  Written: {out_path}')


# ── Validity Exports ──────────────────────────────────────────────────────────

def export_validity(df, item_groups, model, outdir):
    """
    Export validity-related tables:
      - validitas_kor_koef_per_item.xlsx  : Pearson r per item vs. its indicator average
      - Kolerasi-semua-item.xlsx          : full inter-item correlation matrix
      - validitas_pairwise.xlsx           : same-indicator pairwise correlations only
    """
    df_u = df.copy()
    df_u.columns = df_u.columns.str.upper()

    # Collect all raw item columns in model order
    all_items = []
    for lv, indicators in model['outer'].items():
        for ind in indicators:
            all_items.extend(item_groups.get(ind.upper(), []))

    # Only keep items that exist in df_u
    all_items = [c for c in all_items if c in df_u.columns]
    df_items = df_u[all_items]

    # validitas_kor_koef_per_item.xlsx
    vld = pd.DataFrame(index=all_items, columns=['R', 'against'])
    for col in all_items:
        ind_prefix = col[:3]  # e.g. X11
        avg_col = f'AV{ind_prefix}'
        if avg_col in df_u.columns:
            r, _ = stats.pearsonr(df_u[col], df_u[avg_col])
            vld.loc[col, 'R'] = round(r, 3)
            vld.loc[col, 'against'] = avg_col
    vld.to_excel(os.path.join(outdir, 'validitas_kor_koef_per_item.xlsx'))
    print(f'  Written: {outdir}/validitas_kor_koef_per_item.xlsx')

    # Kolerasi-semua-item.xlsx
    corr_all = df_items.corr().round(2)
    corr_all.style.background_gradient(cmap='YlGn').to_excel(
        os.path.join(outdir, 'Kolerasi-semua-item.xlsx')
    )
    print(f'  Written: {outdir}/Kolerasi-semua-item.xlsx')

    # validitas_pairwise.xlsx — same indicator prefix, different items
    long = corr_all.stack().reset_index()
    long.columns = ['var1', 'var2', 'korelasi']

    def _same_ind(row):
        return (row['var1'][:3] == row['var2'][:3]) and (row['var1'] != row['var2'])

    validity = long[long.apply(_same_ind, axis=1)]
    validity.style.background_gradient(cmap='YlGn').set_properties(
        **{'font-size': '12px'}
    ).set_caption('Validitas').to_excel(
        os.path.join(outdir, 'validitas_pairwise.xlsx')
    )
    print(f'  Written: {outdir}/validitas_pairwise.xlsx')


# ── Reliability Exports ───────────────────────────────────────────────────────

def _get_reliability_groups(df, model, item_groups):
    """
    Build ordered list of (label, dataframe_subset) for reliability analysis.
    Order: for each LV, list each indicator group then the LV group.
    """
    df_u = df.copy()
    df_u.columns = df_u.columns.str.upper()

    labels_map = model.get('labels', {})
    ind_labels = model.get('indicator_labels', {})

    groups = []
    for lv, indicators in model['outer'].items():
        for ind in indicators:
            ind_u = ind.upper()
            cols = item_groups.get(ind_u, [])
            if not cols:
                continue
            valid_cols = [c for c in cols if c in df_u.columns]
            if not valid_cols:
                continue
            lbl = f'{ind_u} {ind_labels.get(ind_u, "")}'.strip()
            groups.append((lbl, df_u[valid_cols]))

        # LV-level group
        lv_cols = item_groups.get(lv, [])
        valid_lv = [c for c in lv_cols if c in df_u.columns]
        if valid_lv:
            lbl = f'{lv} {labels_map.get(lv, "")}'.strip()
            groups.append((lbl, df_u[valid_lv]))

    return groups


def export_reliability(df, item_groups, model, outdir):
    """
    Export reliability-related tables:
      - avg_alpha.xlsx             : Cronbach alpha and mean per indicator/LV group
      - sebaran.xlsx               : distribution counts/percentages per Likert value
      - grouping_cronbach_alpha.xlsx : item/indicator/LV level summary table
    """
    df_u = df.copy()
    df_u.columns = df_u.columns.str.upper()

    groups = _get_reliability_groups(df, model, item_groups)
    if not groups:
        print('  WARNING: no item groups found for reliability export.')
        return

    var_labels = [g[0] for g in groups]
    var_dfs    = [g[1] for g in groups]

    # avg_alpha.xlsx
    alphas = [pg.cronbach_alpha(d)[0] for d in var_dfs]
    avgs   = [round(float(np.mean(d.values)), 2) for d in var_dfs]
    rel_df = pd.DataFrame({'var': var_labels, 'alpha': alphas, 'avg': avgs})
    rel_df.to_excel(os.path.join(outdir, 'avg_alpha.xlsx'), index=False)
    print(f'  Written: {outdir}/avg_alpha.xlsx')

    # sebaran.xlsx — add Likert distribution counts and percentages
    def count_val(d, v):
        return int((d.values == v).sum())

    def pct_val(d, v):
        total = d.size
        return round(count_val(d, v) / total * 100, 2) if total else 0.0

    seb_df = rel_df.copy()
    for val in range(1, 6):
        seb_df[val]         = [count_val(d, val) for d in var_dfs]
        seb_df[f'{val} -%'] = [pct_val(d, val)   for d in var_dfs]
    seb_df.to_excel(os.path.join(outdir, 'sebaran.xlsx'))
    print(f'  Written: {outdir}/sebaran.xlsx')

    # grouping_cronbach_alpha.xlsx
    gcal = _build_grouping_cronbach_alpha(df_u, model, item_groups)
    gcal.to_excel(os.path.join(outdir, 'grouping_cronbach_alpha.xlsx'))
    print(f'  Written: {outdir}/grouping_cronbach_alpha.xlsx')


def _build_grouping_cronbach_alpha(df_u, model, item_groups):
    """
    Build a multi-level summary table (item → indicator → LV) with:
    count/% per Likert value 1-5, mean, and Cronbach alpha of parent group.
    """
    # Build lookup: col -> indicator_code, col -> lv_code
    col_to_ind = {}
    col_to_lv  = {}
    for lv, indicators in model['outer'].items():
        for ind in indicators:
            ind_u = ind.upper()
            for col in item_groups.get(ind_u, []):
                col_to_ind[col] = ind_u
                col_to_lv[col]  = lv

    def item_stats(series):
        counts  = series.value_counts().reindex(range(1, 6), fill_value=0)
        pcts    = counts / len(series) * 100
        return pd.Series({
            **{f'{v}_count':   int(counts[v])       for v in range(1, 6)},
            **{f'{v}_percent': round(pcts[v], 2)    for v in range(1, 6)},
            'average': round(series.mean(), 4),
        })

    all_item_cols = [c for c in col_to_ind]
    if not all_item_cols:
        return pd.DataFrame()

    item_summary = df_u[all_item_cols].apply(item_stats).T

    # Cronbach alpha of the indicator group each item belongs to
    def ind_alpha(col):
        ind_u = col_to_ind.get(col)
        if ind_u is None:
            return np.nan
        ind_cols = [c for c in item_groups.get(ind_u, []) if c in df_u.columns]
        if len(ind_cols) < 2:
            return np.nan
        return pg.cronbach_alpha(df_u[ind_cols])[0]

    item_summary['cronbach_alpha'] = [ind_alpha(c) for c in item_summary.index]

    stat_cols = [c for c in item_summary.columns if c != 'cronbach_alpha']
    num_cols  = [c for c in stat_cols if 'percent' in c or c == 'average']
    sum_cols  = [c for c in stat_cols if c not in num_cols]

    # Indicator-level summary
    item_summary['_ind'] = [col_to_ind.get(c, '') for c in item_summary.index]
    ind_agg = {}
    for col in stat_cols:
        if col in num_cols:
            ind_agg[col] = 'mean'
        else:
            ind_agg[col] = 'sum'
    ind_summary = item_summary.groupby('_ind').agg(ind_agg)

    def lv_for_ind(ind_u):
        for lv, inds in model['outer'].items():
            if ind_u in [i.upper() for i in inds]:
                return lv
        return ''

    def ind_alpha_lv(ind_u):
        lv = lv_for_ind(ind_u)
        lv_cols = [c for c in item_groups.get(lv, []) if c in df_u.columns]
        if len(lv_cols) < 2:
            return np.nan
        return pg.cronbach_alpha(df_u[lv_cols])[0]

    ind_summary['cronbach_alpha'] = [ind_alpha_lv(i) for i in ind_summary.index]
    ind_summary.index.name = None

    # LV-level summary
    ind_summary['_lv'] = [lv_for_ind(i) for i in ind_summary.index]
    lv_agg = {c: ('mean' if c in num_cols or c == 'cronbach_alpha' else 'sum')
               for c in ind_summary.columns if c != '_lv'}
    lv_summary = ind_summary.groupby('_lv').agg(lv_agg)
    lv_summary.index.name = None

    item_summary = item_summary.drop(columns=['_ind'])
    ind_summary  = ind_summary.drop(columns=['_lv'])

    return pd.concat([item_summary, ind_summary, lv_summary])


# ── PLSPM Table Exports ───────────────────────────────────────────────────────

def export_plspm_tables(measure, b_measure, items_measure, cr, ave, outdir):
    """
    Export all PLSPM result tables as xlsx files:
      unidimensionality, loading_outer_model, crossloadings,
      inner_model_t_stat_, r2_tipe_inner_model, effects_direct_indirect,
      koefisien_relasi, bootstrap_loading, per_item_outer_loading,
      composite_reliability_ave
    """
    def _save(df, name, float_fmt=None):
        path = os.path.join(outdir, name)
        kw = {'float_format': float_fmt} if float_fmt else {}
        df.style.background_gradient(cmap='YlGn').to_excel(path, **kw)
        print(f'  Written: {outdir}/{name}')

    _save(measure.unidimensionality().round(4),    'unidimensionality.xlsx')
    _save(measure.outer_model().round(4),           'loading_outer_model.xlsx')
    _save(measure.crossloadings().round(4),         'crossloadings.xlsx')

    inner_df = measure.inner_model()
    inner_df.to_excel(os.path.join(outdir, 'inner_model_t_stat_.xlsx'),
                      float_format='%.15e')
    print(f'  Written: {outdir}/inner_model_t_stat_.xlsx')

    _save(measure.inner_summary().round(4),         'r2_tipe_inner_model.xlsx')
    _save(measure.effects().round(4),               'effects_direct_indirect.xlsx')
    _save(measure.path_coefficients().round(4),     'koefisien_relasi.xlsx')
    _save(b_measure.bootstrap().loading().round(4), 'bootstrap_loading.xlsx')

    if items_measure is not None:
        _save(items_measure.outer_model().round(4), 'per_item_outer_loading.xlsx')

    cr_ave_df = pd.DataFrame({'cr': cr, 'ave': ave}).round(4)
    cr_ave_df.to_excel(os.path.join(outdir, 'composite_reliability_ave.xlsx'))
    print(f'  Written: {outdir}/composite_reliability_ave.xlsx')


# ── Summary Results Exports ───────────────────────────────────────────────────

def export_summary_results(model, measure, b_measure, pvalues_df, bootstrap_n, outdir):
    """
    Export summary result files:
      goodness_of_fit.txt, plspm_results.csv, plspm_results.txt,
      indirection_P.txt, p_value.csv, p_value_no_indirect.xlsx
    """
    gof = measure.goodness_of_fit()
    q2  = 1 - np.prod([1 - r for r in measure.inner_summary()['r_squared'] if r > 0])
    boot_te = b_measure.bootstrap().total_effects()
    effects  = b_measure.effects()

    # goodness_of_fit.txt
    with open(os.path.join(outdir, 'goodness_of_fit.txt'), 'w') as f:
        f.write(f'goodness of fit: {gof}\n')
        f.write(f'q_squared: {q2}\n')
    print(f'  Written: {outdir}/goodness_of_fit.txt')

    # p_value.csv and p_value_no_indirect.xlsx
    inner_model_df = measure.inner_model()
    inner_model_df.to_csv(os.path.join(outdir, 'p_value.csv'))
    inner_model_df.to_excel(os.path.join(outdir, 'p_value_no_indirect.xlsx'))
    print(f'  Written: {outdir}/p_value.csv')
    print(f'  Written: {outdir}/p_value_no_indirect.xlsx')

    # plspm_results.csv + plspm_results.txt
    result_rows = []
    for _, row in pvalues_df.iterrows():
        ci_lo = row['ci_lo'] if not np.isnan(row['ci_lo']) else np.nan
        ci_hi = row['ci_hi'] if not np.isnan(row['ci_hi']) else np.nan
        result_rows.append({
            'Effect': row['path'],
            'Type': row['type'],
            'Estimate': round(row['estimate'], 4),
            't-statistic': round(row['t'], 4) if not np.isnan(row['t']) else np.nan,
            'p-value': round(row['p'], 4) if not np.isnan(row['p']) else np.nan,
            'CI Lower': round(ci_lo, 4) if not np.isnan(ci_lo) else np.nan,
            'CI Upper': round(ci_hi, 4) if not np.isnan(ci_hi) else np.nan,
        })
    res_df = pd.DataFrame(result_rows)
    res_df.to_csv(os.path.join(outdir, 'plspm_results.csv'), index=False)
    print(f'  Written: {outdir}/plspm_results.csv')

    txt = 'PLSPM Bootstrap Analysis Results\n'
    txt += '=================================\n\n'
    for _, row in res_df.iterrows():
        txt += f"{row['Effect']} ({row['Type']}):\n"
        txt += f"  Estimate: {row['Estimate']:.4f}\n"
        if not np.isnan(row['t-statistic']):
            txt += f"  t-statistic: {row['t-statistic']:.4f}\n"
        if not np.isnan(row['p-value']):
            txt += f"  p-value: {row['p-value']:.4f}\n"
        if not np.isnan(row['CI Lower']):
            txt += f"  95% CI: [{row['CI Lower']:.4f}, {row['CI Upper']:.4f}]\n"
        txt += '\n'
    txt += '============================\n'
    txt += f'q_squared: {q2:.6f}\n'
    txt += f'goodness of fit: {gof:.6f}\n'
    with open(os.path.join(outdir, 'plspm_results.txt'), 'w') as f:
        f.write(txt)
    print(f'  Written: {outdir}/plspm_results.txt')

    # indirection_P.txt — indirect effects detail with p-values
    _write_indirect_txt(model, measure, b_measure, pvalues_df, bootstrap_n, outdir)


def _write_indirect_txt(model, measure, b_measure, pvalues_df, bootstrap_n, outdir):
    """Write indirection_P.txt with indirect effect estimates and p-values."""
    boot_te = b_measure.bootstrap().total_effects()
    lines = []

    # For each exogenous -> endogenous pair that has indirect effects
    indir_rows = pvalues_df[pvalues_df['type'] == 'indirect']
    if indir_rows.empty:
        return

    # Group indirect effects by (source, target)
    processed = set()
    for _, irow in indir_rows.iterrows():
        path_nodes = [p.strip() for p in irow['path'].split('->')]
        src, tgt = path_nodes[0], path_nodes[-1]
        pair = (src, tgt)

        if pair not in processed:
            processed.add(pair)
            pair_key = f'{src} -> {tgt}'

            # Direct effect
            dir_row = pvalues_df[
                (pvalues_df['path'] == pair_key) & (pvalues_df['type'] == 'direct')
            ]
            direct = dir_row.iloc[0]['estimate'] if not dir_row.empty else np.nan

            # Total effect from bootstrap
            total_est = np.nan
            t_total   = np.nan
            p_total   = np.nan
            ci_lo     = np.nan
            ci_hi     = np.nan
            if pair_key in boot_te.index:
                r = boot_te.loc[pair_key]
                total_est = r['original']
                t_total   = r['t stat.']
                p_total   = 2 * (1 - stats.t.cdf(abs(t_total), df=bootstrap_n - 1))
                ci_lo     = r['perc.025']
                ci_hi     = r['perc.975']

            # Total indirect (sum over all indirect paths for this pair)
            total_indir = measure.effects()
            indir_val = np.nan
            try:
                indir_val = total_indir.loc[pair_key, 'indirect']
            except KeyError:
                pass

            lines.append(f'Path: {src} --> {tgt}')
            lines.append('-' * 40)
            if not np.isnan(direct):
                lines.append(f'Direct effect {src} -> {tgt}: {direct:.4f}')

        # Each indirect path
        est   = irow['estimate']
        t_ind = irow['t']
        p_ind = irow['p']
        hyp   = irow['hypothesis']
        pfx   = f'{hyp}: ' if hyp else ''
        lines.append(
            f'Indirect effect {pfx}{irow["path"]}: {est:.4f}'
            f' (t={t_ind:.4f}, p={p_ind:.4f})'
        )

    # Append totals per pair
    lines.append('')
    processed2 = set()
    for _, irow in indir_rows.iterrows():
        path_nodes = [p.strip() for p in irow['path'].split('->')]
        src, tgt = path_nodes[0], path_nodes[-1]
        pair = (src, tgt)
        if pair in processed2:
            continue
        processed2.add(pair)
        pair_key = f'{src} -> {tgt}'

        try:
            indir_val = measure.effects().loc[pair_key, 'indirect']
        except KeyError:
            indir_val = np.nan

        if pair_key in boot_te.index:
            r = boot_te.loc[pair_key]
            t_total = r['t stat.']
            p_total = 2 * (1 - stats.t.cdf(abs(t_total), df=bootstrap_n - 1))
            ci_lo, ci_hi = r['perc.025'], r['perc.975']
            total_est = r['original']
            lines.append(f'Total indirect effect {src} -> {tgt}: {indir_val:.4f}')
            lines.append(
                f'Total effect {src} -> {tgt}: {total_est:.4f}'
                f' (t={t_total:.4f}, p={p_total:.4f})'
            )
            lines.append(f'95% CI for total effect: [{ci_lo:.4f}, {ci_hi:.4f}]')
        lines.append('')

    with open(os.path.join(outdir, 'indirection_P.txt'), 'w') as f:
        f.write('\n'.join(lines))
    print(f'  Written: {outdir}/indirection_P.txt')


# ── Specs ─────────────────────────────────────────────────────────────────────

def write_specs():
    """Write specs.txt to the project root (alongside plscl.py)."""
    specs = """\
plscl.py — PLS-SEM Analysis Tool
Specifications Summary
======================

PROCESS OVERVIEW
----------------
1. Parses a model definition file specifying latent variables (LVs),
   indicator groups, structural paths, and indirect (mediation) hypotheses.
2. Loads a CSV dataset and computes averaged indicator scores (one per
   indicator group) from raw item-level Likert responses.
3. Runs PLS-SEM (Partial Least Squares Structural Equation Modeling) using
   the CENTROID scheme with Mode A (reflective) measurement.
4. Runs a bootstrap procedure (configurable N iterations) to obtain
   standard errors, t-statistics, and confidence intervals for all paths.
5. Computes composite reliability (CR) and average variance extracted (AVE)
   for each latent variable.
6. Calculates p-values for direct paths (from bootstrap t-stats) and
   indirect/mediation paths (delta method approximation).
7. Runs a secondary PLSPM model using individual items instead of averaged
   indicators to produce per-item outer loadings.
8. Exports all results to the output directory.


OUTPUT FILES
------------

HTML / Visual
  index.html
    Single-page interactive report with embedded SVG structural diagram,
    all statistics tables, and collapsible sections. Rendered in any browser.

  diagram.tex
    LaTeX/TikZ source for the structural model diagram. Compile with pdflatex.

Validity (Measurement Quality)
  validitas_kor_koef_per_item.xlsx
    Pearson correlation coefficient of each item against its indicator average.
    Used to assess item-level convergent validity.

  Kolerasi-semua-item.xlsx
    Full inter-item correlation matrix across all raw items with gradient styling.

  validitas_pairwise.xlsx
    Filtered correlation table: same-indicator pairs only, for checking
    within-indicator coherence.

Reliability (Internal Consistency)
  avg_alpha.xlsx
    Cronbach alpha and grand mean for each indicator group and each LV group.

  sebaran.xlsx
    Distribution of Likert-scale responses (counts and percentages for
    values 1–5) per indicator group and LV group, with averages.

  grouping_cronbach_alpha.xlsx
    Multi-level summary table combining item-level, indicator-level, and
    LV-level statistics (response distribution, average, Cronbach alpha).

PLSPM Structural Results
  loading_outer_model.xlsx
    Weight, loading, communality, and redundancy of each averaged indicator.

  crossloadings.xlsx
    Loading of each indicator on all LVs. Discriminant validity check:
    each indicator should load highest on its own LV.

  unidimensionality.xlsx
    Mode, number of MVs, Cronbach alpha, Dillon-Goldstein rho, and 1st/2nd
    eigenvalues per LV. Assesses reflective construct dimensionality.

  inner_model_t_stat_.xlsx
    Raw inner model output with high-precision t-statistics.

  r2_tipe_inner_model.xlsx
    R-squared, adjusted R-squared, block communality, mean redundancy,
    and AVE per LV. Classifies each LV as exogenous or endogenous.

  effects_direct_indirect.xlsx
    Direct, indirect, and total effects between all LV pairs.

  koefisien_relasi.xlsx
    Path coefficient matrix (structural model coefficients).

  composite_reliability_ave.xlsx
    Composite reliability (CR) and average variance extracted (AVE) per LV.
    Thresholds: CR > 0.70, AVE > 0.50 for acceptable convergent validity.

Bootstrap Results
  bootstrap_loading.xlsx
    Bootstrap statistics (mean, SE, percentiles, t-stat) for outer loadings.

  per_item_outer_loading.xlsx
    Outer loadings from the per-item model (individual items, not averaged).

Summary / Text Results
  goodness_of_fit.txt
    Overall Goodness of Fit index and Q-squared (predictive relevance).

  p_value.csv
    Inner model output in CSV format (direct structural path statistics).

  p_value_no_indirect.xlsx
    Same as above in Excel format.

  plspm_results.csv
    Tabular summary of all direct and indirect effects: estimate, t-stat,
    p-value, and 95% CI for each hypothesis path.

  plspm_results.txt
    Formatted plain-text summary of all effects including GoF and Q².

  indirection_P.txt
    Detailed breakdown of indirect/mediation effects: individual path
    estimates, t-statistics, p-values, total indirect, and total effects
    with confidence intervals.

  specs.txt
    This file. Describes the tool's operations and output types.


SIGNIFICANCE LEVELS
-------------------
  ***  p < 0.001
  **   p < 0.01
  *    p < 0.05
  ns   not significant (p >= 0.05)
"""
    out_path = os.path.join(SCRIPT_DIR, 'specs.txt')
    with open(out_path, 'w') as f:
        f.write(specs)
    print(f'  Written: {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='PLS-SEM analysis — outputs index.html, diagram.tex, and xlsx/txt tables'
    )
    ap.add_argument('csv',   nargs='?', default=DEFAULT_CSV,
                    help=f'Input CSV data file (default: {DEFAULT_CSV})')
    ap.add_argument('model', nargs='?', default=DEFAULT_MODEL,
                    help=f'Model definition file: .py module with a MODEL dict, '
                         f'or legacy .txt DSL (default: {DEFAULT_MODEL})')
    ap.add_argument('--bootstrap', type=int, default=5000, metavar='N',
                    help='Bootstrap iterations (default: 5000)')
    ap.add_argument('--nrows', type=int, default=197, metavar='N',
                    help='Max rows to use from CSV (default: 197)')
    ap.add_argument('--out', default=DEFAULT_OUT, metavar='DIR',
                    help=f'Output directory (default: {DEFAULT_OUT})')
    ap.add_argument('--title', default=None, metavar='NAME',
                    help='Run name shown at the top of index.html '
                         '(default: current time as HH:MM, e.g. "14:32")')
    args = ap.parse_args()

    if args.title is None:
        args.title = datetime.now().strftime('%H:%M')

    os.makedirs(args.out, exist_ok=True)

    print('Loading model definition...')
    model = load_model(args.model)
    print(f'  LVs: {list(model["outer"].keys())}')
    print(f'  Paths: {[(h, f, t) for h, f, t in model["inner"]]}')

    print('Loading and preparing data...')
    df_raw = pd.read_csv(args.csv)
    if str(df_raw.columns[0]).startswith('Unnamed'):
        # Leading column is an unnamed row index (e.g. with_avg.csv), not data
        df_raw = df_raw.set_index(df_raw.columns[0])
        df_raw.index.name = None
    else:
        df_raw.index = range(len(df_raw))
    if args.nrows and len(df_raw) > args.nrows:
        print(f'  Limiting to first {args.nrows} rows (from {len(df_raw)})')
        df_raw = df_raw.iloc[:args.nrows].copy()

    # Load matching meta-input CSV for demographics (same filename, different dir)
    meta_df = None
    meta_path = os.path.join(
        os.path.dirname(args.csv).replace('input', 'meta-input'),
        os.path.basename(args.csv)
    )
    if os.path.isfile(meta_path):
        meta_df = pd.read_csv(meta_path)
        if args.nrows and len(meta_df) > args.nrows:
            meta_df = meta_df.iloc[:args.nrows].copy()
        print(f'  Loaded meta: {meta_path}  ({len(meta_df)} rows)')
    else:
        print(f'  No meta file found at {meta_path}, skipping demographics.')

    df = prepare_data(df_raw, model)
    print(f'  Shape: {df.shape}')

    print('Building item group index...')
    item_groups = get_item_groups(df, model)

    print('Building PLSPM configuration...')
    outer_avg, outer_items = build_configs(model, df)

    print('Running analysis...')
    measure, b_measure, items_measure = run_analysis(df, outer_avg, outer_items, args.bootstrap)

    print('Computing composite reliability and AVE...')
    cr, ave = compute_cr_ave(measure)

    print('Computing p-values...')
    pvalues_df = compute_pvalues(model, b_measure, args.bootstrap)

    print('Computing auto-layout...')
    layout = auto_layout(model)

    print('Generating LaTeX diagram...')
    latex_dir = generate_latex(model, measure, pvalues_df, layout, args.out)
    print('Compiling LaTeX to PDF...')
    compile_latex(latex_dir)

    print('Computing descriptive statistics...')
    desc_html = compute_descriptive_stats(df, model, item_groups, meta_df)

    print('Generating HTML report...')
    generate_html(model, df_raw, measure, b_measure, items_measure,
                  cr, ave, pvalues_df, layout, args.bootstrap, args.out, desc_html, args.title)

    print('Generating DOCX report...')
    generate_docx(model, df_raw, measure, b_measure, items_measure,
                  cr, ave, pvalues_df, layout, args.bootstrap, args.out,
                  item_groups, meta_df, args.title)

    print('Exporting validity tables...')
    export_validity(df, item_groups, model, args.out)

    print('Exporting reliability tables...')
    export_reliability(df, item_groups, model, args.out)

    print('Exporting PLSPM result tables...')
    export_plspm_tables(measure, b_measure, items_measure, cr, ave, args.out)

    print('Exporting summary results...')
    export_summary_results(model, measure, b_measure, pvalues_df, args.bootstrap, args.out)

    print('Writing specs.txt...')
    write_specs()

    out_files = [
        'index.html',
        'report.docx',
        'latex/diagram.tex', 'latex/diagram.pdf',
        'validitas_kor_koef_per_item.xlsx', 'Kolerasi-semua-item.xlsx', 'validitas_pairwise.xlsx',
        'avg_alpha.xlsx', 'sebaran.xlsx', 'grouping_cronbach_alpha.xlsx',
        'loading_outer_model.xlsx', 'crossloadings.xlsx', 'unidimensionality.xlsx',
        'inner_model_t_stat_.xlsx', 'r2_tipe_inner_model.xlsx',
        'effects_direct_indirect.xlsx', 'koefisien_relasi.xlsx',
        'composite_reliability_ave.xlsx', 'bootstrap_loading.xlsx',
        'per_item_outer_loading.xlsx',
        'goodness_of_fit.txt', 'p_value.csv', 'p_value_no_indirect.xlsx',
        'plspm_results.csv', 'plspm_results.txt', 'indirection_P.txt',
    ]
    print(f'\nDone. Outputs in: {os.path.abspath(args.out)}/')
    for f in out_files:
        print(f'  {args.out}/{f}')
    print(f'  specs.txt (project root: {SCRIPT_DIR}/specs.txt)')


if __name__ == '__main__':
    main()
