# ==============================================================================
# Módulo 04: Inferencia Estadística y Selección de Marcadores (Unidad 3)
# Proyecto: Identificación de patrones de k-meros en plásmidos de enterobacterias
# ==============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(Matrix)
  library(ggplot2)
})

cat("====================================================\n")
cat(" Iniciando Módulo 04: Pruebas de Hipótesis Masivas\n")
cat("====================================================\n\n")

# 1. Cargar datos procesados
df_metadata <- readRDS("data/processed/metadata_eda.rds")
matriz_presencia <- readRDS("data/processed/matriz_kmeros_presencia.rds")
kmeros_nombres <- colnames(matriz_presencia)

# Vector de clases (1 = BLEE, 0 = Control)
y <- df_metadata$clase
n_blee <- sum(y == 1)
n_ctrl <- sum(y == 0)

cat(sprintf("Evaluando %d k-meros candidatos en %d plásmidos (BLEE=%d, Control=%d)...\n",
            ncol(matriz_presencia), nrow(matriz_presencia), n_blee, n_ctrl))

# 2. Cálculo vectorizado de tablas de contingencia 2x2 (Ultrarrápido)
# a = BLEE con el k-mero presente
# b = BLEE sin el k-mero
# c = Control con el k-mero presente
# d = Control sin el k-mero

a <- as.numeric(colSums(matriz_presencia[y == 1, ]))
b <- n_blee - a
c <- as.numeric(colSums(matriz_presencia[y == 0, ]))
d <- n_ctrl - c

# 3. Estadístico de Chi-cuadrada vectorizado (con corrección de continuidad de Yates)
N <- n_blee + n_ctrl
numerador <- N * (pmax(0, abs(a * d - b * c) - N / 2))^2
denominador <- (a + b) * (c + d) * (a + c) * (b + d)

# Evitar división por cero
chi2_stat <- ifelse(denominador > 0, numerador / denominador, 0)
p_valores <- pchisq(chi2_stat, df = 1, lower.tail = FALSE)

# 4. Cálculo de Odds Ratio (con suavizado de Haldane-Anscombe +0.5 para evitar Inf)
odds_ratio <- ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
log2_or <- log2(odds_ratio)

# 5. Consolidar tabla de resultados y aplicar corrección FDR (Benjamini-Hochberg)
df_resultados_hipotesis <- tibble(
  kmero = kmeros_nombres,
  freq_blee = a / n_blee,
  freq_control = c / n_ctrl,
  conteo_blee = a,
  conteo_control = c,
  chi2 = chi2_stat,
  p_valor = p_valores,
  p_adj_fdr = p.adjust(p_valores, method = "BH"),
  odds_ratio = odds_ratio,
  log2_or = log2_or
) %>%
  arrange(p_adj_fdr, desc(abs(log2_or)))

# 6. Filtrar marcadores estadísticamente significativos
# Criterio riguroso: p_adj_fdr < 0.001 y |log2(OR)| > 1 (al menos el doble de probabilidad)
marcadores_significativos <- df_resultados_hipotesis %>%
  filter(p_adj_fdr < 0.001 & abs(log2_or) > 1) %>%
  mutate(tipo_marcador = ifelse(log2_or > 0, "Enriquecido en BLEE", "Ausente en BLEE (Control)"))

cat(sprintf("\nTotal de k-meros significativos tras corrección FDR: %d\n", nrow(marcadores_significativos)))
print(table(marcadores_significativos$tipo_marcador))

cat("\nTop 10 k-meros más significativos:\n")
print(marcadores_significativos %>% 
        select(kmero, freq_blee, freq_control, odds_ratio, p_adj_fdr, tipo_marcador) %>% 
        head(10))

# 7. Visualización: Volcano Plot de k-meros (Estadística Inferencial)
df_volcano <- df_resultados_hipotesis %>%
  mutate(
    neg_log10_p = pmin(-log10(p_adj_fdr + 1e-300), 300), # Tope visual en 300
    estado = case_when(
      p_adj_fdr < 0.001 & log2_or > 1  ~ "Enriquecido en BLEE",
      p_adj_fdr < 0.001 & log2_or < -1 ~ "Ausente en BLEE (Control)",
      TRUE                             ~ "No significativo"
    )
  )

p_volcano <- ggplot(df_volcano, aes(x = log2_or, y = neg_log10_p, color = estado)) +
  geom_point(alpha = 0.5, size = 1.5) +
  scale_color_manual(values = c("Enriquecido en BLEE" = "#E41A1C", 
                                "Ausente en BLEE (Control)" = "#377EB8", 
                                "No significativo" = "grey70")) +
  geom_vline(xintercept = c(-1, 1), linetype = "dashed", color = "black") +
  geom_hline(yintercept = -log10(0.001), linetype = "dashed", color = "black") +
  labs(
    title = "Volcano Plot: Selección Inferencial de k-meros (Prueba Chi-cuadrada + FDR)",
    subtitle = "Identificación de firmas presentes y ausentes en plásmidos BLEE",
    x = "Log2 Odds Ratio (Magnitud del efecto)",
    y = "-Log10 p-valor ajustado (FDR)",
    color = "Clasificación del Marcador"
  ) +
  theme_minimal()

ggsave("results/figures/04_volcano_plot_kmeros.png", p_volcano, width = 8, height = 5.5)

# 8. Guardar resultados y submatriz filtrada para el Modelado Bayesiano (Módulo 05)
write.csv(marcadores_significativos, "results/marcadores_kmeros_significativos.csv", row.names = FALSE)

# Seleccionar los top 500 marcadores más discriminativos para entrenar los modelos
top_kmeros <- head(marcadores_significativos$kmero, 500)
matriz_top_presencia <- matriz_presencia[, top_kmeros]

saveRDS(marcadores_significativos, "data/processed/marcadores_significativos.rds")
saveRDS(matriz_top_presencia, "data/processed/matriz_top500_presencia.rds")

cat("\n====================================================\n")
cat(" Módulo 04 completado con éxito.\n")
cat(" Volcano Plot guardado en: 'results/figures/04_volcano_plot_kmeros.png'\n")
cat(" Tabla de marcadores en: 'results/marcadores_kmeros_significativos.csv'\n")
cat("====================================================\n")