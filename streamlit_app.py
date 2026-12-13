# ============================================================
# DASHBOARD WEBGIS — SUIVI DES PLANTATIONS LOUGA–BANDEGNE
# ============================================================

import streamlit as st
import pandas as pd
import geopandas as gpd
import folium
from streamlit_folium import st_folium
import plotly.express as px
from pathlib import Path
import shapely.geometry
import json
from pyproj import Transformer
import rasterio
from rasterio.warp import transform_bounds
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image
import base64
import io
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION GÉNÉRALE
# ============================================================
st.set_page_config(page_title="WebGIS — Louga–Bandegne", page_icon="🌿", layout="wide")
DATA_DIR = Path("data")
RESULTATS_DIR = Path("resultats")

# Palettes de couleurs pour chaque indice spectral
PALETTES = {
    "NDVI": "RdYlGn",
    "SAVI": "YlGn",
    "EVI":  "plasma",
    "NDMI": "BrBG",
}

# Couleurs associées à chaque état sanitaire
COULEURS_ETAT = {
    "arbre en bonne sante": "green",
    "arbre peu stresse":    "yellow",
    "arbre stresse":        "orange",
    "arbre tres stresse":   "darkred",
    "arbre mort":           "red"
}

# ============================================================
# FONCTIONS DE CHARGEMENT
# ============================================================

@st.cache_data
def charger_csv(nom):
    """Charge un CSV depuis data/ et stocke son nom dans attrs."""
    chemin = DATA_DIR / nom
    if chemin.exists():
        df = pd.read_csv(chemin)
        df.attrs["fichier_source"] = nom
        return df
    return pd.DataFrame()

@st.cache_data
def charger_csv_flexible(*noms_possibles):
    """Cherche le premier CSV existant parmi une liste de noms."""
    for nom in noms_possibles:
        chemin = DATA_DIR / nom
        if chemin.exists():
            df = pd.read_csv(chemin)
            df.attrs["fichier_source"] = nom
            return df
    return pd.DataFrame()

@st.cache_data
def charger_shp(nom):
    """Charge un shapefile et force le CRS WGS84."""
    chemin = DATA_DIR / nom
    if not chemin.exists():
        return gpd.GeoDataFrame()
    gdf = gpd.read_file(chemin)
    return gdf.to_crs("EPSG:4326") if gdf.crs and gdf.crs.to_epsg() != 4326 else gdf

# ============================================================
# UTILITAIRES DE NETTOYAGE DES POINTS
# ============================================================

def normaliser_mois(df):
    """
    Recalcule le mois effectif depuis Date_image (format JJ/MM/AAAA).
    Pourquoi ? La colonne `Mois` du CSV est remplie à "Mars" partout
    (bug d'export GEE), alors que Date_image varie de mai à juillet.
    """
    if df.empty or "Date_image" not in df.columns:
        return df
    df = df.copy()
    # Conversion tolérante (dayfirst pour JJ/MM/AAAA)
    df["_date"] = pd.to_datetime(df["Date_image"], format="%d/%m/%Y", errors="coerce")
    mois_map = {1:"Janvier",2:"Février",3:"Mars",4:"Avril",5:"Mai",6:"Juin",
                7:"Juillet",8:"Août",9:"Septembre",10:"Octobre",
                11:"Novembre",12:"Décembre"}
    df["Mois_recalc"] = df["_date"].dt.month.map(mois_map)
    # Si Date_image est vide → on retombe sur la colonne Mois d'origine
    df["Mois_effectif"] = df["Mois_recalc"].fillna(df.get("Mois", "Inconnu"))
    # Indicateur booléen : observation terrain réelle ?
    df["_observation_terrain"] = df["_date"].notna()
    return df

@st.cache_data
def convertir_points(df, col_x="X", col_y="Y"):
    """
    Convertit un DataFrame en GeoDataFrame WGS84.
    Priorité 1 : colonne .geo (déjà en lon/lat).
    Priorité 2 : reprojection UTM 28N depuis X/Y.
    """
    if df.empty:
        return gpd.GeoDataFrame()
    
    # --- Priorité 1 : .geo (plus fiable et plus rapide) ---
    if ".geo" in df.columns:
        try:
            geometries, indices = [], []
            for idx, val in df[".geo"].items():
                if isinstance(val, str) and val.strip():
                    try:
                        geom_dict = json.loads(val)
                        geometries.append(shapely.geometry.shape(geom_dict))
                        indices.append(idx)
                    except Exception:
                        pass
            if geometries:
                df_ok = df.loc[indices].copy()
                df_ok["geometry"] = geometries
                return gpd.GeoDataFrame(df_ok, geometry="geometry", crs="EPSG:4326")
        except Exception:
            pass
    
    # --- Priorité 2 : reprojection X/Y ---
    if col_x not in df.columns or col_y not in df.columns:
        return gpd.GeoDataFrame()
    transformer = Transformer.from_crs("EPSG:32628", "EPSG:4326", always_xy=True)
    df_clean = df.dropna(subset=[col_x, col_y]).copy()
    df_clean["geometry"] = df_clean.apply(
        lambda r: shapely.geometry.Point(*transformer.transform(r[col_x], r[col_y])), axis=1)
    return gpd.GeoDataFrame(df_clean, geometry="geometry", crs="EPSG:4326")

def dedupliquer_points(gdf):
    """
    Réduit plusieurs lignes par point (une par mois) à UNE seule
    ligne par system:index, en moyennant les indices spectraux.
    Pourquoi ? Sur la carte, on veut 1 marker par entité SIG
    (≈ 1 666), pas 1 marker par ligne CSV (≈ 11 662).
    """
    if gdf.empty:
        return gdf
    if "system:index" not in gdf.columns:
        return gdf
    
    cols_num = [c for c in ["NDVI", "SAVI", "EVI", "NDMI"] if c in gdf.columns]
    cols_str = [c for c in ["Etat_arbre", "TYPESOL", "Mois_effectif",
                            "_observation_terrain"] if c in gdf.columns]
    
    # Dictionnaire d'agrégation
    agg_dict = {**{c: "mean" for c in cols_num},
                **{c: "first" for c in cols_str},
                "geometry": "first"}
    
    gdf_grp = gdf.groupby("system:index", as_index=False).agg(agg_dict)
    return gpd.GeoDataFrame(gdf_grp, geometry="geometry", crs=gdf.crs)

# ============================================================
# RASTER : GeoTIFF → PNG + légende
# ============================================================

@st.cache_data
def raster_to_array_with_legend(tif_path, band=1, cmap_name="RdYlGn",
                                 indice_name="NDVI", alpha=0.7):
    """Convertit un GeoTIFF en image PNG colorisée + une légende PNG (base64)."""
    if not tif_path.exists():
        return None, None, None, None, None
    try:
        with rasterio.open(tif_path) as src:
            data = src.read(band).astype(float)
            nodata = src.nodata
            if nodata is not None:
                data[data == nodata] = np.nan
            bounds = src.bounds
            crs = src.crs
    except Exception:
        return None, None, None, None, None
    
    vals = data[~np.isnan(data)]
    if len(vals) == 0:
        return None, None, None, None, None
    
    vmin = float(np.nanpercentile(vals, 2))
    vmax = float(np.nanpercentile(vals, 98))
    
    cmap = plt.get_cmap(cmap_name)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap(norm(data))
    rgba = (rgba * 255).astype(np.uint8)
    rgba[..., 3] = np.where(np.isnan(data), 0, int(alpha * 255))
    img = Image.fromarray(rgba)
    
    try:
        bounds_wgs = transform_bounds(crs, 'EPSG:4326',
                                       bounds.left, bounds.bottom,
                                       bounds.right, bounds.top)
        extent = [[bounds_wgs[1], bounds_wgs[0]], [bounds_wgs[3], bounds_wgs[2]]]
    except Exception:
        return None, None, None, None, None
    
    # Génération de la légende
    fig, ax = plt.subplots(figsize=(4, 0.6))
    gradient = np.linspace(vmin, vmax, 256).reshape(1, -1)
    ax.imshow(gradient, aspect='auto', cmap=cmap_name, extent=[vmin, vmax, 0, 1])
    ax.set_yticks([])
    ax.set_xticks([vmin, (vmin + vmax) / 2, vmax])
    ax.set_xticklabels([f'{vmin:.2f}', f'{(vmin + vmax) / 2:.2f}', f'{vmax:.2f}'], fontsize=8)
    ax.set_xlabel(f'{indice_name}', fontsize=9, fontweight='bold')
    plt.tight_layout()
    buf_leg = io.BytesIO()
    fig.savefig(buf_leg, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    buf_leg.seek(0)
    legend_b64 = base64.b64encode(buf_leg.getvalue()).decode()
    return np.array(img), extent, vmin, vmax, legend_b64

# ============================================================
# CHARGEMENT DES DONNÉES
# ============================================================
df_points    = charger_csv("Indices_points_plantation_mensuels_2026.csv")
df_matrice   = charger_csv("Matrice_Transition.csv")   # peut être vide
df_metriques = charger_csv_flexible("Metriques_Precision_2026.csv",
                                     "Metriques_Precision.csv")
df_surfaces  = charger_csv_flexible("Surfaces_Par_Classe_2026.csv",
                                     "Surfaces_Par_Classe.csv")

shp_buffer      = charger_shp("Autoroute_a_peage_Buffer_500m.shp")
shp_reboisement = charger_shp("limite_champ_reboisement_compensatoir.shp")
shp_talus       = charger_shp("surface_talus_Regrouper.shp")

# --- Nettoyage des points ---
df_points  = normaliser_mois(df_points)
gdf_points = convertir_points(df_points)
gdf_points_unique = dedupliquer_points(gdf_points)  # 1 point par system:index

# ============================================================
# 1. EN-TÊTE ET KPI
# ============================================================
st.title("🌿 WebGIS de suivi des plantations — Louga–Bandegne")
st.markdown(
    "**Prototype fonctionnel** — Autoroute Dakar–Tivaouane–Saint-Louis "
    "— Période : **Mars à Septembre 2026**"
)
st.info(
    "ℹ️ **Note méthodologique** — Les états sanitaires réellement **observés sur le terrain** "
    "proviennent de **96 observations** réalisées en mai et juillet 2026. "
    "Les autres états (affectés automatiquement par un script Python) sont **exclus du calcul du taux de survie** "
    "et signalés en gris sur la carte. "
    "Les indices spectraux (NDVI, SAVI, EVI, NDMI) sont extraits de composites Sentinel-2. "
    "⚠️ *Faidherbia albida* perd son feuillage en saison humide : biais phénologique possible."
)

# --- Vérification des fichiers présents ---
fichiers_attendus = {
    "Indices_points_plantation_mensuels_2026.csv": df_points,
    "Matrice_Transition.csv": df_matrice,
    "Metriques_Precision_2026.csv": df_metriques,
    "Surfaces_Par_Classe_2026.csv": df_surfaces,
}
manquants = [nom for nom, df in fichiers_attendus.items() if df.empty]
if manquants:
    st.warning(
        f"⚠️ **{len(manquants)} fichier(s) manquant(s) dans `data/` :** "
        + ", ".join(f"`{m}`" for m in manquants)
        + " — Certaines sections afficheront les valeurs de référence du mémoire."
    )

# --- Avertissement si septembre absent ---
if not df_points.empty and "Mois_effectif" in df_points.columns:
    mois_presents = df_points["Mois_effectif"].value_counts().to_dict()
    if "Septembre" not in mois_presents:
        st.error(
            "🔴 **Aucune donnée de septembre 2026 dans le CSV des points.** "
            f"Mois présents : {', '.join(mois_presents.keys())}. "
            "Les KPI sont calculés sur les données disponibles (mars à juillet)."
        )

# ------------------------------------------------------------
# DISTINCTION FONDAMENTALE :
#   - observations_terrain = lignes avec Date_image renseignée (≈ 96)
#   - points_sig_affectes  = lignes avec Date_image vide (affectées par script)
# ------------------------------------------------------------
if "_observation_terrain" in df_points.columns:
    df_terrain = df_points[df_points["_observation_terrain"]].copy()
    df_affecte = df_points[~df_points["_observation_terrain"]].copy()
else:
    df_terrain = pd.DataFrame()
    df_affecte = df_points.copy()

NB_OBS_TERRAIN = len(df_terrain.drop_duplicates(subset="system:index")) \
                 if not df_terrain.empty and "system:index" in df_terrain.columns \
                 else 0
NB_POINTS_UNIQUES = len(gdf_points_unique) if not gdf_points_unique.empty else 0

# --- Données de référence du mémoire ---
SURFACE_BUFFER_HA = 1583.65
SURFACE_REBOIS_HA = 10.37
SURFACE_TALUS_HA  = 2.85
NB_TALUS          = 18
CUMUL_CHIRPS_MM   = 332.5
NB_OBS_MEMOIRE    = 96   # valeur officielle du mémoire

# --- Alertes NDVI calculées sur points uniques ---
if not gdf_points_unique.empty and "NDVI" in gdf_points_unique.columns:
    nb_alertes = int((gdf_points_unique["NDVI"] < 0.2).sum())
else:
    nb_alertes = 0

# ------------------------------------------------------------
# Affichage des KPI (2 lignes de 4)
# ------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Buffer autoroutier", f"{SURFACE_BUFFER_HA:,.0f} ha".replace(",", " "),
          "≈ 158 307 pixels @10 m")
c2.metric("Reboisement compensatoire", f"{SURFACE_REBOIS_HA} ha", "Mémoire")
c3.metric("Talus végétalisés", f"{NB_TALUS}", f"≈ {SURFACE_TALUS_HA} ha")
c4.metric("Observations terrain", f"{NB_OBS_TERRAIN}" if NB_OBS_TERRAIN else "96",
          "mai + juillet 2026" if NB_OBS_TERRAIN else "valeur mémoire")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Entités SIG d'alignement", f"{NB_POINTS_UNIQUES}",
          "Points uniques (≠ inventaire certifié)")
c6.metric("Cumul CHIRPS mars–sept.", f"{CUMUL_CHIRPS_MM} mm", "Pas de normale de réf.")
c7.metric("Alertes NDVI < 0,2", f"{nb_alertes}", "Sur points uniques",
          delta_color="inverse")
c8.metric("Observations mémoire", f"{NB_OBS_MEMOIRE}", "Référence officielle")

st.caption(
    "⚠️ **Pourquoi pas de « taux de survie » ?** Le CSV contient ≈ 11 662 lignes "
    "(≈ 1 666 points × 7 mois) dont **11 095 états ont été affectés automatiquement par script Python**. "
    "Présenter un taux de survie basé sur ces lignes serait trompeur. Seules les **96 observations terrain** "
    "(mai + juillet 2026) sont fiables. Les 1 666 entités SIG ne constituent pas un inventaire "
    "certifié d'arbres distincts (le rapport technique mentionne **1 410 plants** sur ~15 km)."
)
st.divider()

# ============================================================
# 2. RÉPARTITION DES ÉTATS SANITAIRES (sur observations terrain)
# ============================================================
st.header("🌡️ Répartition des états sanitaires (observations terrain)")

if not df_terrain.empty and "Etat_arbre" in df_terrain.columns:
    # Dédupliquer pour ne compter qu'un état par point
    df_terrain_unique = df_terrain.drop_duplicates(subset="system:index") \
                        if "system:index" in df_terrain.columns else df_terrain
    
    repartition = df_terrain_unique["Etat_arbre"].value_counts().reset_index()
    repartition.columns = ["État sanitaire", "Nombre d'observations"]
    
    col_r1, col_r2 = st.columns([1, 1])
    with col_r1:
        st.dataframe(repartition, use_container_width=True, hide_index=True)
        st.caption(f"Total : **{len(df_terrain_unique)}** observations terrain "
                   f"(mémoire : **{NB_OBS_MEMOIRE}** attendues).")
    with col_r2:
        fig_pie = px.pie(
            repartition, names="État sanitaire", values="Nombre d'observations",
            title="Répartition réelle (observations terrain)",
            color="État sanitaire",
            color_discrete_map={
                "arbre en bonne sante": "green",
                "arbre peu stresse":    "yellow",
                "arbre stresse":        "orange",
                "arbre tres stresse":   "darkred",
                "arbre mort":           "red"
            }
        )
        st.plotly_chart(fig_pie, use_container_width=True)
else:
    st.info(
        f"Aucune observation terrain détectée dans le CSV (colonne `Date_image` vide partout). "
        f"Le mémoire en annonce **{NB_OBS_MEMOIRE}** — vérifier l'export GEE."
    )

st.divider()

# ============================================================
# 3. CHIFFRES CLÉS DU MÉMOIRE
# ============================================================
st.header("📊 Chiffres clés du mémoire")

with st.expander("Valeurs moyennes des indices (mars → septembre 2026)", expanded=False):
    donnees_cles = pd.DataFrame({
        "Compartiment": ["Buffer", "Reboisement", "Alignement", "Talus"],
        "NDVI mars":    [0.128, 0.095, 0.120, 0.093],
        "NDVI sept.":   [0.393, 0.243, 0.409, 0.315],
        "Δ NDVI":       [0.265, 0.148, 0.289, 0.222],
    })
    st.dataframe(donnees_cles, use_container_width=True, hide_index=True)
    st.caption(
        "Source : mémoire, Résumé p.9 et §3.2. Les 18 talus montrent une variation de NDVI "
        "entre +0,093 et +0,388 (moyenne +0,221)."
    )

with st.expander("Qualité de la classification supervisée (GEE)", expanded=False):
    if not df_metriques.empty:
        st.dataframe(df_metriques, use_container_width=True, hide_index=True)
        st.caption(f"Source : `{df_metriques.attrs.get('fichier_source', 'CSV')}` "
                   "— échantillon de validation (30 % des points d'entraînement).")
    else:
        st.info("Fichier `Metriques_Precision_2026.csv` absent — valeurs du mémoire :")
        st.markdown(
            """
            | Indicateur | Mars 2026 | Septembre 2026 |
            |---|---|---|
            | Précision globale | 63,41 % | 70,73 % |
            | Coefficient Kappa | 0,397 | 0,522 |
            """
        )

with st.expander("NDVI selon le type pédologique (sept. 2026)", expanded=False):
    df_ped = pd.DataFrame({
        "Type de sol": ["Ferrugineux tropicaux (Dior)", "Rouge Brun (Dek / Dek-Dior)"],
        "NDVI moyen": [0.451, 0.363],
        "n (points)": [856, 810],
    })
    st.dataframe(df_ped, use_container_width=True, hide_index=True)
    st.caption("⚠️ Différence à interpréter en tenant compte de l'autocorrélation spatiale (§3.4.3).")

st.divider()

# ============================================================
# 4. SURFACES PAR CLASSE
# ============================================================
st.header("📐 Surfaces par classe d'occupation du sol (GEE)")

if not df_surfaces.empty:
    col_s1, col_s2 = st.columns([1, 1])
    with col_s1:
        st.dataframe(df_surfaces, use_container_width=True, hide_index=True)
    with col_s2:
        # Détection automatique des colonnes Surface_*_ha
        cols_surf = [c for c in df_surfaces.columns
                     if "Surface" in c and "ha" in c.lower()]
        periode_col = next((c for c in df_surfaces.columns
                            if c.lower() in ("periode", "période", "date")), None)
        if cols_surf and periode_col:
            df_long = df_surfaces.melt(
                id_vars=periode_col, value_vars=cols_surf,
                var_name="Classe", value_name="Surface (ha)"
            )
            df_long["Classe"] = (df_long["Classe"]
                                 .str.replace("Surface_", "", regex=False)
                                 .str.replace("_ha", "", regex=False)
                                 .str.replace("_", " ", regex=False))
            fig_surf = px.bar(
                df_long, x="Classe", y="Surface (ha)", color=periode_col,
                barmode="group", title="Évolution des surfaces par classe",
                color_discrete_sequence=["#f4a460", "#2e8b57"]
            )
            st.plotly_chart(fig_surf, use_container_width=True)
    st.caption(f"Source : `{df_surfaces.attrs.get('fichier_source', 'CSV')}` — "
               "calculs GEE sur le buffer 500 m (3 classes).")
else:
    st.warning("Fichier `Surfaces_Par_Classe_2026.csv` introuvable dans `data/`.")
st.divider()

# ============================================================
# 5. CARTE INTERACTIVE
# ============================================================
st.header("🗺️ Carte interactive avec requêtes et 4 indices")

# --- Pré-calcul : min/max NDVI réels (pour calibrer le slider) ---
if not gdf_points_unique.empty and "NDVI" in gdf_points_unique.columns:
    _ndvi_vals = gdf_points_unique["NDVI"].dropna()
    NDVI_MIN = float(np.floor(_ndvi_vals.min() * 100) / 100) if len(_ndvi_vals) > 0 else 0.0
    NDVI_MAX = float(np.ceil(_ndvi_vals.max() * 100) / 100) if len(_ndvi_vals) > 0 else 1.0
    if NDVI_MAX - NDVI_MIN < 0.01:      # sécurité anti-slider bloqué
        NDVI_MAX = NDVI_MIN + 0.01
else:
    NDVI_MIN, NDVI_MAX = 0.0, 1.0

col_map1, col_map2 = st.columns([1, 3])

with col_map1:
    st.markdown("**1. Fond de carte**")
    fond = st.radio("Fond", ["Satellite", "Plan (OSM)"], label_visibility="collapsed")

    st.markdown("**2. Couches à superposer**")
    couches_choisies = st.multiselect(
        "Couches",
        ["Buffer 500m", "Reboisement", "Talus", "Points de plantation"],
        default=["Buffer 500m", "Reboisement", "Talus", "Points de plantation"]
    )

    st.markdown("**3. Raster (indice ou classification)**")
    mois_raster = st.selectbox("Mois", ["Aucun", "Septembre", "Mars", "Variation"])
    if mois_raster in ["Septembre", "Mars", "Variation"]:
        if mois_raster == "Variation":
            indice_raster = st.selectbox("Indice de variation", list(PALETTES.keys()))
        else:
            indice_raster = st.selectbox(
                "Type", ["Classification", "NDVI", "SAVI", "EVI", "NDMI"]
            )
    else:
        indice_raster = None

    st.markdown("**4. Filtre état sanitaire**")
    if not gdf_points_unique.empty and "Etat_arbre" in gdf_points_unique.columns:
        etats_disponibles = gdf_points_unique["Etat_arbre"].dropna().unique().tolist()
        etats_choisis = st.multiselect("États", etats_disponibles,
                                        default=etats_disponibles)
    else:
        etats_choisis = []

    st.markdown("**5. Filtre NDVI**")
    # Slider calé sur les valeurs réelles du CSV
    # → évite d'éliminer tous les points (bug de la v1)
    seuil_ndvi = st.slider(
        "Seuil NDVI min",
        min_value=NDVI_MIN,
        max_value=NDVI_MAX,
        value=NDVI_MIN,          # valeur par défaut = minimum réel
        step=0.01,
        help=f"Valeurs du CSV : min = {NDVI_MIN:.2f}, max = {NDVI_MAX:.2f}"
    )

    st.markdown("**6. Requête spatiale (buffer)**")
    utiliser_buffer = st.checkbox("Activer")
    if utiliser_buffer:
        point_x = st.number_input("Longitude", value=-16.38, format="%.6f")
        point_y = st.number_input("Latitude",  value=15.58,  format="%.6f")
        rayon_m = st.number_input("Rayon (m)", value=500, step=100)

with col_map2:
    # --------------------------------------------------------
    # APPLICATION SUCCESSIVE DES FILTRES
    # --------------------------------------------------------
    df_points_filtres = gdf_points_unique.copy()
    n_apres_dedup = len(df_points_filtres)

    # Filtre 1 : état sanitaire
    if etats_choisis and "Etat_arbre" in df_points_filtres.columns:
        df_points_filtres = df_points_filtres[
            df_points_filtres["Etat_arbre"].isin(etats_choisies)
        ]
    n_apres_etat = len(df_points_filtres)

    # Filtre 2 : seuil NDVI (calculé sur moyenne par point)
    if not df_points_filtres.empty and "NDVI" in df_points_filtres.columns:
        df_points_filtres = df_points_filtres[
            df_points_filtres["NDVI"] >= seuil_ndvi
        ]
    n_apres_ndvi = len(df_points_filtres)

    # Filtre 3 : buffer spatial
    if utiliser_buffer and not df_points_filtres.empty:
        rayon_deg = rayon_m / 111000
        buffer_zone = shapely.geometry.Point(point_x, point_y).buffer(rayon_deg)
        df_points_filtres = df_points_filtres[
            df_points_filtres.geometry.within(buffer_zone)
        ]
    n_final = len(df_points_filtres)

    # --- Affichage des compteurs de filtre (debug) ---
    with st.expander("🔎 Détails des filtres appliqués", expanded=False):
        st.write(f"- Points uniques au départ : **{n_apres_dedup}**")
        st.write(f"- Après filtre état sanitaire : **{n_apres_etat}**")
        st.write(f"- Après filtre NDVI ≥ {seuil_ndvi:.2f} : **{n_apres_ndvi}**")
        st.write(f"- Après filtre spatial : **{n_final}**")

    # --- Création de la carte ---
    m = folium.Map(location=[15.58, -16.38], zoom_start=13, tiles=None)

    if fond == "Satellite":
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri", name="Satellite Esri"
        ).add_to(m)
    else:
        folium.TileLayer("OpenStreetMap", name="OSM").add_to(m)

    # --- Vecteurs ---
    if "Buffer 500m" in couches_choisies and not shp_buffer.empty:
        folium.GeoJson(shp_buffer, name="Buffer 500m",
                       style_function=lambda x: {"color": "#d62728", "weight": 2,
                                                  "fillOpacity": 0}).add_to(m)
    if "Reboisement" in couches_choisies and not shp_reboisement.empty:
        folium.GeoJson(shp_reboisement, name="Reboisement",
                       style_function=lambda x: {"color": "#e80909", "weight": 2,
                                                  "fillOpacity": 0.3}).add_to(m)
    if "Talus" in couches_choisies and not shp_talus.empty:
        folium.GeoJson(shp_talus, name="Talus",
                       style_function=lambda x: {"color": "#9467bd", "weight": 2,
                                                  "fillOpacity": 0.6}).add_to(m)

    # --- Points de plantation ---
    if "Points de plantation" in couches_choisies and not df_points_filtres.empty:
        fg_points = folium.FeatureGroup(name="Plantations")
        for _, row in df_points_filtres.iterrows():
            etat = row.get("Etat_arbre", "")
            # Couleur selon l'état (gris si inconnu / affecté automatiquement)
            couleur = COULEURS_ETAT.get(etat, "gray")
            
            ndvi_val = row.get("NDVI", float('nan'))
            ndvi_txt = f"{ndvi_val:.3f}" if pd.notna(ndvi_val) else "n/a"
            obs_txt = "Oui" if row.get("_observation_terrain", False) else "Non (affecté)"
            popup = (
                f"<b>ID :</b> {str(row.get('system:index', 'n/a'))[:25]}…<br>"
                f"<b>État sanitaire :</b> {etat or 'n/a'}<br>"
                f"<b>Observation terrain :</b> {obs_txt}<br>"
                f"<b>NDVI moyen :</b> {ndvi_txt}"
            )
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=3, color=couleur, fill=True,
                fillColor=couleur, fillOpacity=0.8, popup=popup
            ).add_to(fg_points)
        fg_points.add_to(m)
    elif "Points de plantation" in couches_choisies:
        # Message visible si aucun point ne passe les filtres
        st.warning(
            "⚠️ **Aucun point ne passe les filtres actuels.** "
            "Essayez de réduire le seuil NDVI ou de sélectionner plus d'états sanitaires."
        )

    # --- Raster ---
    legend_html = None
    if mois_raster != "Aucun" and indice_raster:
        tif_path = None
        band = 1
        palette_choisie = None
        indice_label = indice_raster

        if mois_raster == "Variation":
            tif_path = DATA_DIR / f"Variation_{indice_raster}_Mars_Septembre_2026.tif"
            palette_choisie = "RdBu"
            indice_label = f"Δ {indice_raster}"
        elif indice_raster == "Classification":
            tif_path = DATA_DIR / f"Carte_{mois_raster}_2026.tif"
            palette_choisie = "Set1"
            indice_label = f"Classification {mois_raster}"
        else:
            tif_path = DATA_DIR / f"Indices_{mois_raster}_2026.tif"
            band = {"NDVI": 1, "SAVI": 2, "EVI": 3, "NDMI": 4}.get(indice_raster, 1)
            palette_choisie = PALETTES.get(indice_raster, "RdYlGn")

        if tif_path and tif_path.exists():
            png_array, extent, vmin, vmax, legend_b64 = raster_to_array_with_legend(
                tif_path, band=band, cmap_name=palette_choisie,
                indice_name=indice_label, alpha=0.7
            )
            if png_array is not None:
                folium.raster_layers.ImageOverlay(
                    image=png_array, bounds=extent, opacity=0.7,
                    name=indice_label
                ).add_to(m)
                st.success(f"✅ {indice_label} affiché ({tif_path.name})")
                legend_html = f"""
                <div style="position: fixed; bottom: 50px; right: 50px;
                            width: 250px; background: white; border: 2px solid grey;
                            z-index: 9999; font-size: 12px; padding: 8px;
                            border-radius: 5px;">
                    <b>{indice_label}</b><br>
                    <img src="data:image/png;base64,{legend_b64}" style="width: 100%;"><br>
                    <small>Valeurs : {vmin:.2f} → {vmax:.2f}</small>
                </div>
                """
        else:
            st.error(f"Fichier introuvable : `{tif_path.name if tif_path else 'n/a'}`")

    folium.LayerControl().add_to(m)
    if legend_html:
        m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=1200, height=600, returned_objects=[])

    # --- Résumé des filtres ---
    st.caption(f"**{n_final} points uniques** affichés sur la carte.")

    # --- Légende sanitaire ---
    st.markdown("**Légende des états sanitaires :**")
    cols_legende = st.columns(len(COULEURS_ETAT))
    for i, (etat, couleur) in enumerate(COULEURS_ETAT.items()):
        with cols_legende[i]:
            st.markdown(
                f"<span style='color:{couleur}; font-size:20px;'>●</span> {etat}",
                unsafe_allow_html=True
            )
    st.markdown(
        "<span style='color:gray; font-size:20px;'>●</span> état inconnu / affecté automatiquement",
        unsafe_allow_html=True
    )

st.divider()

# ============================================================
# 6. CATALOGUE ET TÉLÉCHARGEMENTS
# ============================================================
st.header("🗂️ Catalogue et téléchargement des données")
tab1, tab2, tab3 = st.tabs(["📄 CSV", "🗺️ GeoJSON", "🖼️ GeoTIFF"])

with tab1:
    if not df_points.empty:
        st.download_button("⬇️ Points (CSV)",
                           df_points.to_csv(index=False).encode('utf-8'),
                           "points.csv", "text/csv")
    if not df_metriques.empty:
        st.download_button("⬇️ Métriques précision (CSV)",
                           df_metriques.to_csv(index=False).encode('utf-8'),
                           "metriques.csv", "text/csv")
    if not df_surfaces.empty:
        st.download_button("⬇️ Surfaces par classe (CSV)",
                           df_surfaces.to_csv(index=False).encode('utf-8'),
                           "surfaces.csv", "text/csv")

with tab2:
    if not shp_buffer.empty:
        st.download_button("⬇️ Buffer (GeoJSON)", shp_buffer.to_json(),
                           "buffer.geojson", "application/json")
    if not shp_talus.empty:
        st.download_button("⬇️ Talus (GeoJSON)", shp_talus.to_json(),
                           "talus.geojson", "application/json")
    if not shp_reboisement.empty:
        st.download_button("⬇️ Reboisement (GeoJSON)", shp_reboisement.to_json(),
                           "reboisement.geojson", "application/json")

with tab3:
    for tif in sorted(DATA_DIR.glob("*.tif")):
        with open(tif, "rb") as f:
            st.download_button(f"⬇️ {tif.name}", f.read(),
                               tif.name, "image/tiff", key=f"dl_{tif.name}")

st.divider()

# ============================================================
# 7. GRAPHIQUES
# ============================================================
st.header("📈 Résultats et Analyses")
col_g1, col_g2 = st.columns(2)

with col_g1:
    # Box plot NDVI vs état sanitaire (sur observations terrain)
    if not df_terrain.empty and "NDVI" in df_terrain.columns \
       and "Etat_arbre" in df_terrain.columns:
        df_box = df_terrain.dropna(subset=["Etat_arbre", "NDVI"]).copy()
        if "system:index" in df_box.columns:
            df_box = df_box.groupby(["system:index", "Etat_arbre"],
                                     as_index=False)["NDVI"].mean()
        fig = px.box(
            df_box, x="Etat_arbre", y="NDVI", color="Etat_arbre",
            title="NDVI vs État sanitaire (observations terrain uniquement)"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Pas assez de données terrain pour le box plot NDVI.")

with col_g2:
    png_files = sorted(RESULTATS_DIR.glob("*.png")) if RESULTATS_DIR.exists() else []
    if png_files:
        figure_choisie = st.selectbox("Choisir une figure", [p.name for p in png_files])
        st.image(str(RESULTATS_DIR / figure_choisie),
                 caption=figure_choisie, width="stretch")
    else:
        st.info("Aucune figure PNG dans `resultats/`.")

st.divider()

# ============================================================
# 8. MATRICE DE TRANSITION
# ============================================================
st.header("🔁 Matrice de transition (mars → septembre 2026)")

if not df_matrice.empty:
    st.dataframe(df_matrice, use_container_width=True)
    st.caption(f"Source : `{df_matrice.attrs.get('fichier_source', 'CSV')}`.")
else:
    st.info(
        "ℹ️ `Matrice_Transition.csv` absent — valeurs de référence du mémoire (§3.1.3) :"
    )
    df_matrice_ref = pd.DataFrame({
        "Classe (mars 2026)": ["Sol nu", "Végétation basse", "Plantations"],
        "Stabilité (%)": [99.16, 29.22, 58.80],
    })
    col_m1, col_m2 = st.columns([1, 1])
    with col_m1:
        st.dataframe(df_matrice_ref, use_container_width=True, hide_index=True)
    with col_m2:
        fig_mat = px.bar(
            df_matrice_ref, x="Classe (mars 2026)", y="Stabilité (%)",
            color="Classe (mars 2026)",
            title="Stabilité inter-classes (mars → sept. 2026)",
            color_discrete_sequence=["#e8ff0f", "#60ff40", "#00ffff"]
        )
        fig_mat.update_layout(showlegend=False)
        st.plotly_chart(fig_mat, use_container_width=True)
    st.caption(
        "🔍 **Lecture** : 99,16 % des pixels « sol nu » en mars restent « sol nu » en septembre. "
        "Seuls 29,22 % de la végétation basse et 58,80 % des plantations conservent leur classe — "
        "dynamique saisonnière + limites de classification (confusion sol nu / arbres morts)."
    )

st.divider()

# ============================================================
# 9. AVERTISSEMENT MÉTHODOLOGIQUE + CRÉDITS
# ============================================================
st.warning(
    "**Précaution d'interprétation** — Cette étude décrit une **évolution saisonnière intra-annuelle** "
    "(mars → septembre 2026). Elle ne permet pas d'isoler un effet causal propre aux aménagements. "
    "L'absence de normale climatique 1991-2020 ou d'indice SPI empêche de qualifier une anomalie "
    "pluviométrique annuelle. Le cumul CHIRPS de 332,5 mm n'est donc pas interprété comme excédentaire "
    "ou déficitaire (mémoire, p.73)."
)

st.caption("© Awa Camara Diallo — Master 2 UAM — Octobre 2026")
