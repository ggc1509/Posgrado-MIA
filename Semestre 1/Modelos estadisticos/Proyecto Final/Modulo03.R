# ==============================================================================
# Módulo 03: Análisis Exploratorio de Datos (EDA) y Visualización (Unidad 1)
# Proyecto: Identificación de patrones de k-meros en plásmidos de enterobacterias
# ==============================================================================

# 1. Cargar librerías necesarias
suppressPackageStartupMessages({
  library(tidyverse)
  library(Matrix)
  library(irlba)       # PCA rápido e incremental para matrices dispersas
  library(umap)        # Reducción no lineal de dimensionalidad
  library(ggplot2)
  library(gridExtra)
})

cat("====================================================\n")
cat(" Iniciando Módulo 03: Análisis Exploratorio (EDA)\n")
cat("====================================================\n\n")

# 2. Cargar datos del Módulo 01 y Módulo 02
df_metadata <- readRDS("data/processed/metadata_inicial.rds")
matriz_conteos <- readRDS("data/processed/matriz_kmeros_conteos.rds")
matriz_presencia <- readRDS("data/processed/matriz_kmeros_presencia.rds")

# Crear carpeta de salida para gráficas del proyecto
dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)

# 3. Estadística Descriptiva (Subtema 1.3 y 1.5)
cat("Calculando estadísticas descriptivas...\n")

# A. Riqueza de k-meros distintos por plásmido
df_metadata <- df_metadata %>%
  mutate(
    kmeros_distintos = rowSums(matriz_presencia),
    total_kmeros_conteos = rowSums(matriz_conteos)
  )

# Resumen numérico por grupo
resumen_eda <- df_metadata %>%
  group_by(etiqueta) %>%
  summarise(
    n = n(),
    mediana_longitud = median(longitud),
    iqr_longitud = IQR(longitud),
    mediana_kmeros_distintos = median(kmeros_distintos),
    iqr_kmeros_distintos = IQR(kmeros_distintos)
  )

print(resumen_eda)
write.csv(resumen_eda, "results/resumen_estadistico_eda.csv", row.names = FALSE)

# 4. Visualizaciones de Distribución e Identificación de Atípicos (Subtemas 1.4 y 1.5)
cat("\nGenerando visualizaciones exploratorias...\n")

# Gráfica 1: Distribución de longitudes por etiqueta (Boxplot + Jitter)
p1 <- ggplot(df_metadata, aes(x = etiqueta, y = longitud / 1000, fill = etiqueta)) +
  geom_boxplot(alpha = 0.6, outlier.colour = "red", outlier.shape = 1) +
  scale_y_log10() +
  labs(title = "Distribución de Longitud Plasmidial",
       x = "Clase", y = "Longitud (kb, escala log10)") +
  theme_minimal() +
  theme(legend.position = "none")

# Gráfica 2: Riqueza de k-meros únicos detectados por plásmido
p2 <- ggplot(df_metadata, aes(x = etiqueta, y = kmeros_distintos, fill = etiqueta)) +
  geom_violin(alpha = 0.5) +
  geom_boxplot(width = 0.2, alpha = 0.8) +
  labs(title = "Diversidad de k-meros Únicos por Plásmido",
       x = "Clase", y = "Número de k-meros distintos") +
  theme_minimal() +
  theme(legend.position = "none")

g_distribucion <- grid.arrange(p1, p2, ncol = 2)
ggsave("results/figures/01_distribucion_y_atipicos.png", g_distribucion, width = 10, height = 5)

# 5. Reducción de Dimensionalidad con PCA para Matrices Dispersas (Subtema 1.4)
cat("\nCalculando Análisis de Componentes Principales (PCA con irlba)...\n")

# Transformación Log-normal de frecuencias continuas (CLR simplificado)
# Normalización por longitud de plásmido
frecuencias_relativas <- matriz_conteos / df_metadata$longitud
matriz_log <- log1p(frecuencias_relativas * 1000)

# PCA trunco mediante irlba (rápido en i7 para matrices grandes)
pca_res <- prcomp_irlba(matriz_log, n = 10, center = TRUE, scale. = TRUE)

# Varianza explicada por las primeras componentes
var_explicada <- (pca_res$sdev^2) / sum(pca_res$sdev^2) * 100

df_pca <- tibble(
  PC1 = pca_res$x[, 1],
  PC2 = pca_res$x[, 2],
  etiqueta = df_metadata$etiqueta
)

p_pca <- ggplot(df_pca, aes(x = PC1, y = PC2, color = etiqueta)) +
  geom_point(alpha = 0.6, size = 1.8) +
  labs(
    title = "PCA del Espacio Plasmidial basado en k-meros (k=9)",
    x = sprintf("PC1 (%.2f%% varianza)", var_explicada[1]),
    y = sprintf("PC2 (%.2f%% varianza)", var_explicada[2]),
    color = "Clase"
  ) +
  theme_minimal()

ggsave("results/figures/02_pca_kmeros.png", p_pca, width = 7, height = 5)

# 6. Proyección UMAP para Capturar Patrones No Lineales
cat("Calculando proyección UMAP...\n")
set.seed(42)

# Ejecutar UMAP sobre los primeros 10 componentes principales del PCA
umap_config <- umap.defaults
umap_config$n_neighbors <- 15
umap_res <- umap(pca_res$x, config = umap_config)

df_umap <- tibble(
  UMAP1 = umap_res$layout[, 1],
  UMAP2 = umap_res$layout[, 2],
  etiqueta = df_metadata$etiqueta
)

p_umap <- ggplot(df_umap, aes(x = UMAP1, y = UMAP2, color = etiqueta)) +
  geom_point(alpha = 0.6, size = 1.8) +
  labs(
    title = "Proyección UMAP de Plásmidos BLEE vs. Control",
    x = "UMAP 1",
    y = "UMAP 2",
    color = "Clase"
  ) +
  theme_minimal()

ggsave("results/figures/03_umap_kmeros.png", p_umap, width = 7, height = 5)

# 7. Detección de Plásmidos Atípicos (Outliers Estadísticos)
# Plásmidos con distancias extremas al centroide en el espacio PCA
centroide_global <- colMeans(pca_res$x[, 1:2])
distancias <- sqrt((pca_res$x[, 1] - centroide_global[1])^2 + (pca_res$x[, 2] - centroide_global[2])^2)

# Considerar atípicos aquellos con distancia > percentil 99
limite_outlier <- quantile(distancias, 0.99)
df_metadata$es_atipico <- distancias > limite_outlier

cat(sprintf("\nPlásmidos identificados como atípicos (outliers): %d\n", sum(df_metadata$es_atipico)))

# Guardar metadatos actualizados con variables del EDA
saveRDS(df_metadata, "data/processed/metadata_eda.rds")
saveRDS(matriz_log, "data/processed/matriz_log_normalizada.rds")

cat("\n====================================================\n")
cat(" Módulo 03 completado con éxito.\n")
cat(" Gráficas guardadas en: 'results/figures/'\n")
cat(" Tabla descriptiva en: 'results/resumen_estadistico_eda.csv'\n")
cat("====================================================\n")

