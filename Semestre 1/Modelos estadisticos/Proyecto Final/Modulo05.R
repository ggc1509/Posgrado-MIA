# ==============================================================================
# Módulo 05: 
a (Unidad 2)
# Proyecto: Identificación de patrones de k-meros en plásmidos de enterobacterias
# ==============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(Matrix)
  library(e1071)     # Naive Bayes
  library(arm)       # Regresión Logística Bayesiana (bayesglm)
  library(caret)     # Partición estratificada y matrices de confusión
  library(pROC)      # Curvas ROC y AUC
})

cat("====================================================\n")
cat(" Iniciando Módulo 05: Modelado Predictivo Bayesiano\n")
cat("====================================================\n\n")

set.seed(42)

# 1. Cargar datos procesados del Módulo 04
df_metadata <- readRDS("data/processed/metadata_eda.rds")
matriz_top500 <- readRDS("data/processed/matriz_top500_presencia.rds")
marcadores_sig <- readRDS("data/processed/marcadores_significativos.rds")

# Convertir la matriz dispersa top 500 a data.frame estándar (es ligero: 3000 x 500)
df_features <- as.data.frame(as.matrix(matriz_top500))
y_factor <- factor(df_metadata$clase, levels = c(0, 1), labels = c("Control", "BLEE"))

# 2. Partición Estratificada Train (80%) / Test (20%)
idx_train <- createDataPartition(y_factor, p = 0.80, list = FALSE)

X_train <- df_features[idx_train, ]
y_train <- y_factor[idx_train]

X_test  <- df_features[-idx_train, ]
y_test  <- y_factor[-idx_train]

cat(sprintf("Conjunto de Entrenamiento: %d plásmidos | Conjunto de Prueba: %d plásmidos\n\n",
            nrow(X_train), nrow(X_test)))

# ==============================================================================
# MODELO 1: Clasificador Naive Bayes (Distribución de Bernoulli con Laplace)
# ==============================================================================
cat("1. Entrenando Modelo Naive Bayes (Bernoulli)...\n")

# Convertir variables binarias (0/1) a factores para que naiveBayes use Bernoulli
X_train_nb <- as.data.frame(lapply(X_train, factor, levels = c(0, 1)))
X_test_nb  <- as.data.frame(lapply(X_test, factor, levels = c(0, 1)))

modelo_nb <- naiveBayes(x = X_train_nb, y = y_train, laplace = 1)

# Predicciones en conjunto de prueba
prob_nb <- predict(modelo_nb, X_test_nb, type = "raw")[, "BLEE"]
pred_nb <- predict(modelo_nb, X_test_nb, type = "class")

cm_nb <- confusionMatrix(pred_nb, y_test, positive = "BLEE")
roc_nb <- roc(y_test, prob_nb, levels = c("Control", "BLEE"), direction = "<", quiet = TRUE)

cat(sprintf("   -> Exactitud (Accuracy) Naive Bayes: %.4f\n", cm_nb$overall["Accuracy"]))
cat(sprintf("   -> Sensibilidad: %.4f | Especificidad: %.4f | ROC-AUC: %.4f\n\n",
            cm_nb$byClass["Sensitivity"], cm_nb$byClass["Specificity"], auc(roc_nb)))

# ==============================================================================
# MODELO 2: Regresión Logística Bayesiana (Prior Cauchy / t-Student)
# ==============================================================================
cat("2. Entrenando Regresión Logística Bayesiana (bayesglm)...\n")

# Usamos los top 150 k-meros para estabilidad y velocidad óptima de inferencia bayesiana
top_n_glm <- 150
df_train_glm <- X_train[, 1:top_n_glm]
df_train_glm$clase <- ifelse(y_train == "BLEE", 1, 0)

df_test_glm <- X_test[, 1:top_n_glm]

# Ajuste bayesiano con prior Cauchy (estándar de Gelman et al. para regresión logística)
modelo_bayes_glm <- bayesglm(
  clase ~ .,
  data = df_train_glm,
  family = binomial(link = "logit"),
  prior.mean = 0,
  prior.scale = 2.5,
  prior.df = 1
)

# Predicciones probabilísticas a posteriori en Test
prob_bglm <- predict(modelo_bayes_glm, newdata = df_test_glm, type = "response")
pred_bglm <- factor(ifelse(prob_bglm >= 0.5, "BLEE", "Control"), levels = c("Control", "BLEE"))

cm_bglm <- confusionMatrix(pred_bglm, y_test, positive = "BLEE")
roc_bglm <- roc(y_test, prob_bglm, levels = c("Control", "BLEE"), direction = "<", quiet = TRUE)

cat(sprintf("   -> Exactitud (Accuracy) Reg. Logística Bayesiana: %.4f\n", cm_bglm$overall["Accuracy"]))
cat(sprintf("   -> Sensibilidad: %.4f | Especificidad: %.4f | ROC-AUC: %.4f\n\n",
            cm_bglm$byClass["Sensitivity"], cm_bglm$byClass["Specificity"], auc(roc_bglm)))

# ==============================================================================
# 3. Extracción de Pesos Posteriores y Comparación Visual de Curvas ROC
# ==============================================================================
coef_summary <- summary(modelo_bayes_glm)$coefficients %>%
  as.data.frame() %>%
  rownames_to_column("kmero") %>%
  filter(kmero != "(Intercept)") %>%
  rename(beta_posterior = Estimate, error_std = `Std. Error`, z_val = `z value`, p_val = `Pr(>|z|)`) %>%
  arrange(p_val)

cat("Top 10 k-meros con mayor peso predictivo en la Regresión Logística Bayesiana:\n")
print(head(coef_summary, 10))

# Gráfica comparativa de Curvas ROC
df_roc_nb <- tibble(
  FPR = 1 - roc_nb$specificities,
  TPR = roc_nb$sensitivities,
  Modelo = sprintf("Naive Bayes Bernoulli (AUC = %.3f)", auc(roc_nb))
)

df_roc_bglm <- tibble(
  FPR = 1 - roc_bglm$specificities,
  TPR = roc_bglm$sensitivities,
  Modelo = sprintf("Regresión Logística Bayesiana (AUC = %.3f)", auc(roc_bglm))
)

df_roc_total <- bind_rows(df_roc_nb, df_roc_bglm)

p_roc <- ggplot(df_roc_total, aes(x = FPR, y = TPR, color = Modelo)) +
  geom_line(linewidth = 1.2) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey50") +
  scale_color_manual(values = c("#1B9E77", "#D95F02")) +
  labs(
    title = "Comparación de Modelos Bayesianos para Diagnóstico BLEE",
    subtitle = "Evaluación en conjunto de prueba independiente (20% de plásmidos)",
    x = "Tasa de Falsos Positivos (1 - Especificidad)",
    y = "Tasa de Verdaderos Positivos (Sensibilidad)",
    color = "Modelo Predictivo"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

ggsave("results/figures/05_curvas_roc_bayesianos.png", p_roc, width = 8, height = 6)

# Guardar modelos y resultados para el Módulo 06 (Validación Cruzada y Mapeo BLAST)
saveRDS(list(
  modelo_nb = modelo_nb,
  modelo_bayes_glm = modelo_bayes_glm,
  coef_bayesianos = coef_summary,
  roc_nb = roc_nb,
  roc_bglm = roc_bglm,
  cm_nb = cm_nb,
  cm_bglm = cm_bglm
), "data/processed/resultados_modelos_bayesianos.rds")

write.csv(coef_summary, "results/coeficientes_regresion_bayesiana.csv", row.names = FALSE)

cat("\n====================================================\n")
cat(" Módulo 05 completado con éxito.\n")
cat(" Curvas ROC guardadas en: 'results/figures/05_curvas_roc_bayesianos.png'\n")
cat(" Coeficientes guardados en: 'results/coeficientes_regresion_bayesiana.csv'\n")
cat("====================================================\n")