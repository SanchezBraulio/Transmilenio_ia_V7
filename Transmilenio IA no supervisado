import math
import pandas as pd
import folium
from typing import List, Dict, Tuple, Optional

# --- LIBRERÍAS DE MACHINE LEARNING ---
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# 1. SISTEMA DE TRANSPORTE BASADO EN APRENDIZAJE NO SUPERVISADO----------------------------------------------------------------------

class SistemaTransmilenioNoSupervisado:
    def __init__(self, n_clusters: int = 6):
        """
        Inicializa el sistema utilizando un modelo de Clustering (K-Means).
        No requiere base de conocimientos ni reglas humanas precargadas.
        """
        self.n_clusters = n_clusters
        self.coordenadas_estaciones: Dict[str, Tuple[float, float]] = {}
        self.df_red: Optional[pd.DataFrame] = None
        
        # Inicializamos las herramientas de Machine Learning No Supervisado
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)

    def entrenar_modelo_clusters(self, df_red: pd.DataFrame):
        """
        Método Núcleo de Aprendizaje No Supervisado:
        El modelo analiza las coordenadas (Latitud, Longitud) de las estaciones y,
        sin intervención humana, descubre la estructura de macro-zonas de la ciudad.
        """
        self.df_red = df_red.copy()
        
        # 1. Extraer las coordenadas geográficas únicas como nuestras características (features)
        X = self.df_red[['latitud', 'longitud']].drop_duplicates().reset_index(drop=True)
        
        # Mapear nombres de estaciones a sus coordenadas físicas para uso posterior
        for _, row in self.df_red.iterrows():
            self.coordenadas_estaciones[row['nom_est']] = (row['latitud'], row['longitud'])
        
        # 2. Escalar los datos para que la latitud y la longitud tengan el mismo peso matemático
        X_scaled = self.scaler.fit_transform(X)
        
        # 3. El algoritmo K-Means 'aprende' los patrones espaciales y asigna cada estación a un grupo
        X['cluster_id'] = self.kmeans.fit_predict(X_scaled)
        
        # 4. Cruzar los resultados devuelta con nuestro conjunto de datos principal de la red
        cluster_map = dict(zip(zip(X['latitud'], X['longitud']), X['cluster_id']))
        self.df_red['cluster_id'] = self.df_red.apply(
            lambda row: cluster_map.get((row['latitud'], row['longitud'])), axis=1
        )
        
        print(f"🤖 [IA] Aprendizaje No Supervisado completado con éxito.")
        print(f"📌 Se han descubierto e identificado {self.n_clusters} macro-zonas operativas de forma autónoma.\n")

    def sugerir_estaciones_hermanas(self, estacion_origen: str) -> List[str]:
        """
        Analiza el comportamiento espacial. En lugar de calcular una ruta paso a paso, 
        identifica qué estaciones comparten el mismo clúster o patrón de zona de influencia.
        """
        if self.df_red is None or estacion_origen not in self.coordenadas_estaciones:
            return []
        
        # Obtener el ID del cluster al que pertenece la estación consultada
        filas_estacion = self.df_red[self.df_red['nom_est'] == estacion_origen]
        if filas_estacion.empty:
            return []
            
        cluster_actual = filas_estacion.iloc[0]['cluster_id']
        
        # Filtrar todas las estaciones que caen dentro del mismo patrón oculto
        estaciones_similares = self.df_red[self.df_red['cluster_id'] == cluster_actual]['nom_est'].unique()
        return [est for est in estaciones_similares if est != estacion_origen]



# 2. CONSTRUCCIÓN AUTOMATIZADA DE LA RED (PIPELINE DE DATOS - ETL) ----------------------------------------------------------------------

def construir_red_no_supervisada(url_estaciones: str, url_trazados: str, clusters: int = 6) -> SistemaTransmilenioNoSupervisado:
    """Descarga los datos directamente de la nube, limpia inconsistencias y entrena el sistema."""
    sistema = SistemaTransmilenioNoSupervisado(n_clusters=clusters)

    # 1. Leer Bases de Datos desde Google Drive usando Pandas 
    try:
        df_est = pd.read_csv(url_estaciones, encoding='utf-8')
        df_traz = pd.read_csv(url_trazados, encoding='utf-8')
    except UnicodeDecodeError:
        df_est = pd.read_csv(url_estaciones, encoding='latin-1')
        df_traz = pd.read_csv(url_trazados, encoding='latin-1')

    # 2. Limpieza de datos (Data Wrangling)
    df_est.columns = df_est.columns.str.strip()
    df_traz.columns = df_traz.columns.str.strip()

    df_est['nom_est'] = df_est['nom_est'].astype(str).str.strip()
    df_traz['nom_trazado'] = df_traz['nom_trazado'].astype(str).str.strip() if 'nom_trazado' in df_traz.columns else ""
    df_est['id_trazado'] = df_est['id_trazado'].astype(str).str.strip()
    df_traz['id_trazado'] = df_traz['id_trazado'].astype(str).str.strip()

    # 3. Hacer JOIN (Unir) las tablas por su llave de relación 'id_trazado'
    df_red = pd.merge(df_est, df_traz, on='id_trazado', how='inner')

    # 4. Pasar los datos limpios al motor de Machine Learning
    sistema.entrenar_modelo_clusters(df_red)

    return sistema

# 3. VISUALIZACIÓN INTERACTIVA CON FOLIUM (MAPA DE CLUSTERS)  ----------------------------------------------------------------------

def visualizar_clusters_mapa(sistema: SistemaTransmilenioNoSupervisado):
    """Genera un mapa interactivo HTML donde los colores diferencian las zonas descubiertas por la IA."""
    if sistema.df_red is None or not sistema.coordenadas_estaciones:
        print("❌ No hay datos suficientes para graficar el mapa.")
        return

    # Centrar el mapa dinámicamente en la primera estación registrada de la red
    estacion_centro = list(sistema.coordenadas_estaciones.keys())[0]
    coord_centro = sistema.coordenadas_estaciones[estacion_centro]
    mapa = folium.Map(location=coord_centro, zoom_start=11, tiles='CartoDB positron')

    # Paleta de colores para asignar dinámicamente a cada macro-zona (Cluster)
    colores_disponibles = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'cadetblue', 'darkpurple']

    # Filtrar estaciones duplicadas para pintarlas una única vez en el mapa
    df_estaciones_unicas = sistema.df_red.drop_duplicates(subset=['nom_est'])

    for _, row in df_estaciones_unicas.iterrows():
        nombre = row['nom_est']
        cluster_id = int(row['cluster_id'])
        
        # Asignar color según el grupo numérico que el modelo calculó
        color_asignado = colores_disponibles[cluster_id % len(colores_disponibles)]
        
        folium.CircleMarker(
            location=[row['latitud'], row['longitud']],
            radius=6,
            color=color_asignado,
            fill=True,
            fill_color=color_asignado,
            fill_opacity=0.7,
            popup=f"<b>Estación:</b> {nombre}<br><b>Macro-Zona (Cluster):</b> {cluster_id}"
        ).add_to(mapa)

    # Guardar el mapa HTML en el directorio local
    nombre_archivo = "Zonas_Descubiertas_Transmilenio.html"
    mapa.save(nombre_archivo)
    print(f"🗺️ Mapa interactivo generado con éxito: '{nombre_archivo}'")
    print("👉 Abre este archivo en tu navegador web para explorar los patrones espaciales descubiertos.")


# 4. EJECUCIÓN PRINCIPAL --------------------------------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    print("===========================================================================")
    print(" Cargando Datos y Ejecutando Aprendizaje No Supervisado (K-Means) ")
    print("===========================================================================")
    
    # Enlaces de descarga directa de las bases de datos originales en Google Drive
    url_estaciones_drive = "https://drive.google.com/uc?export=download&id=1LtZWNRZJSA6pvzsatA7EmsqmOiOTI0oA"
    url_trazados_drive = "https://drive.google.com/uc?export=download&id=1PrSW4Y134lm0IvHckMtD_4RjgZuor8U6"
    
    try:
        # Solicitamos procesar la red dividiendo el sistema de transporte en 6 macro-zonas autónomas
        sistema_transporte_ai = construir_red_no_supervisada(url_estaciones_drive, url_trazados_drive, clusters=6)
        
        # --- PRUEBA E INFERENCIA DEL MODELO DE MACHINE LEARNING ---
        estacion_analisis = "Terminal"
        print(f"🔍 Evaluando vecindad e influencia de transporte para: '{estacion_analisis}'")
        
        estaciones_relacionadas = sistema_transporte_ai.sugerir_estaciones_hermanas(estacion_analisis)
        
        if estaciones_relacionadas:
            print(f"💡 La IA determinó que las siguientes estaciones pertenecen al mismo patrón operativo/regional:")
            # Mostramos un extracto de las primeras 6 estaciones encontradas en su clúster
            for est in estaciones_relacionadas[:6]:
                print(f"   • {est}")
            print(f"   • ... y {len(estaciones_relacionadas) - 6} estaciones más en esta misma zona.\n")
        else:
            print("❌ La estación no fue encontrada o el modelo no pudo clasificarla.\n")
        
        # --- GENERAR EL MAPA VISUAL ---
        visualizar_clusters_mapa(sistema_transporte_ai)
            
    except Exception as error:
        print(f"⚠️ Ocurrió un error al procesar el modelo no supervisado: {error}")
        print("Por favor, verifica tu conexión a Internet y que los IDs de los enlaces sigan vigentes.")
