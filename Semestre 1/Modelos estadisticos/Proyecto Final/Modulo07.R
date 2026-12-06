# ==============================================================================
# Módulo 07: Extracción de Regiones Molde (250 pb) para Diseño de Primers (PCR / LAMP)
# Proyecto: Identificación de patrones de k-meros en plásmidos de enterobacterias
# ==============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(Biostrings)
})

cat("====================================================\n")
cat(" Iniciando Módulo 07: Regiones Molde para Primers\n")
cat("====================================================\n\n")

# 1. Cargar secuencias crudas y los resultados del modelo bayesiano
seqs_blee <- readDNAStringSet("data/raw/plasmidos_blee.fasta")
seqs_control <- readDNAStringSet("data/raw/plasmidos_control.fasta")
res_mod05 <- readRDS("data/processed/resultados_modelos_bayesianos.rds")

# 2. Seleccionar los Top 5 k-meros con mayor efecto positivo hacia BLEE (beta_posterior > 0)
top_positivos <- res_mod05$coef_bayesianos %>%
  filter(beta_posterior > 0) %>%
  arrange(p_val) %>%
  head(5)

cat("Top 5 k-meros positivos seleccionados para extracción de regiones molde:\n")
print(top_positivos %>% dplyr::select(kmero, beta_posterior, error_std, p_val))
cat("\n")

# 3. Extraer ventanas consenso de 250 pb y evaluar conservación in silico
ventana_total <- 250
flanco <- floor((ventana_total - 9) / 2) # ~120 pb a cada lado del k-mero de 9 nt

resultados_regiones <- list()
secuencias_molde_fasta <- DNAStringSet()

for (i in 1:nrow(top_positivos)) {
  kmer_actual <- top_positivos$kmero[i]
  kmer_dna <- DNAString(kmer_actual)
  
  # Buscar el k-mero en todos los plásmidos BLEE
  hits_blee <- vmatchPattern(kmer_dna, seqs_blee)
  idx_con_hit <- which(lengths(hits_blee) > 0)
  
  # Extraer todas las ventanas de 250 pb donde aparece este k-mero en BLEE
  ventanas_extraidas <- list()
  longitudes_blee <- Biostrings::width(seqs_blee)
  
  for (idx in idx_con_hit) {
    pos <- start(hits_blee[[idx]])[1]
    ini <- pos - flanco
    fin <- pos + 8 + flanco
    
    # Verificar que la ventana no se salga de los límites del plásmido
    if (ini >= 1 && fin <= longitudes_blee[idx]) {
      ventanas_extraidas[[length(ventanas_extraidas) + 1]] <- subseq(seqs_blee[[idx]], start = ini, end = fin)
    }
  }
  
  conjunto_ventanas <- DNAStringSet(ventanas_extraidas)
  
  # Construir la secuencia consenso de 250 pb (base más frecuente en cada posición)
  matriz_consenso <- consensusMatrix(conjunto_ventanas, as.prob = TRUE)
  bases_validas <- c("A", "C", "G", "T")
  matriz_acgt <- matriz_consenso[bases_validas, ]
  
  seq_consenso_str <- paste0(bases_validas[apply(matriz_acgt, 2, which.max)], collapse = "")
  
  # Calcular el porcentaje de conservación promedio en las 250 posiciones
  conservacion_promedio <- mean(apply(matriz_acgt, 2, max)) * 100
  
  # Evaluar contenido de GC (%) usando nchar() sobre la cadena consenso
  consenso_dna <- DNAString(seq_consenso_str)
  gc_content <- (sum(letterFrequency(consenso_dna, letters = c("G", "C"))) / nchar(seq_consenso_str)) * 100
  
  # Prevalencia del k-mero núcleo en BLEE vs Control
  prev_blee <- (length(idx_con_hit) / length(seqs_blee)) * 100
  hits_ctrl <- vmatchPattern(kmer_dna, seqs_control)
  prev_ctrl <- (sum(lengths(hits_ctrl) > 0) / length(seqs_control)) * 100
  
  # Guardar en objeto DNAStringSet para exportar a FASTA
  nombre_fasta <- sprintf("Candidato_%02d_kmer_%s_beta_%.2f_GC_%.1f%%_Cons_%.1f%%",
                          i, kmer_actual, top_positivos$beta_posterior[i], gc_content, conservacion_promedio)
  secuencias_molde_fasta <- c(secuencias_molde_fasta, setNames(DNAStringSet(consenso_dna), nombre_fasta))
  
  resultados_regiones[[i]] <- tibble(
    candidato = i,
    kmero_nucleo = kmer_actual,
    beta_posterior = round(top_positivos$beta_posterior[i], 3),
    prev_blee_pct = round(prev_blee, 1),
    prev_control_pct = round(prev_ctrl, 1),
    conservacion_250pb_pct = round(conservacion_promedio, 1),
    contenido_gc_pct = round(gc_content, 1),
    secuencia_molde_250pb = seq_consenso_str
  )
}

df_regiones_primers <- bind_rows(resultados_regiones)

# 4. Mostrar resumen y exportar resultados
cat("Resumen de regiones molde consenso (250 pb) para diseño de primers:\n")
print(df_regiones_primers %>% dplyr::select(-secuencia_molde_250pb))

write.csv(df_regiones_primers, "results/regiones_molde_primers_250pb.csv", row.names = FALSE)
writeXStringSet(secuencias_molde_fasta, "results/candidatos_primers_PCR_LAMP.fasta")

cat("\n====================================================\n")
cat(" Módulo 07 completado con éxito.\n")
cat(" FASTA listo para Primer3/LAMP: 'results/candidatos_primers_PCR_LAMP.fasta'\n")
cat(" Tabla detallada guardada en: 'results/regiones_molde_primers_250pb.csv'\n")
cat("====================================================\n")