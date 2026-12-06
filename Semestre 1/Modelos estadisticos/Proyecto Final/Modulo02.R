# ==============================================================================
# Módulo 02: Extracción de k-meros y Construcción de Matriz Dispersa
# Proyecto: Identificación de patrones de k-meros en plásmidos de enterobacterias
# Germán Godínez Cardoza
# 
# ==============================================================================

# 1. Cargar librerías necesarias
suppressPackageStartupMessages({
  library(Biostrings)
  library(tidyverse)
  library(Matrix)
})

cat("====================================================\n")
cat(" Iniciando Módulo 02: Extracción de k-meros (k = 9)\n")
cat("====================================================\n\n")

# 2. Cargar metadatos y secuencias descargadas
if (!file.exists("data/processed/metadata_inicial.rds")) {
  stop("No se encontró 'metadata_inicial.rds'. Asegúrate de haber ejecutado el Módulo 01.")
}

df_metadata <- readRDS("data/processed/metadata_inicial.rds")
seqs_blee <- readDNAStringSet("data/raw/plasmidos_blee.fasta")
seqs_control <- readDNAStringSet("data/raw/plasmidos_control.fasta")

# Combinar todas las secuencias en una sola estructura de Biostrings
todas_secuencias <- c(seqs_blee, seqs_control)

# Parámetro del k-mero
k_val <- 9
cat(sprintf("Procesando %d secuencias con k = %d...\n", length(todas_secuencias), k_val))

# 3. Función optimizada para conteo de k-meros por lotes
construir_matriz_kmeros <- function(dna_set, k = 9, batch_size = 300) {
  n_seqs <- length(dna_set)
  n_lotes <- ceiling(n_seqs / batch_size)
  
  lista_lotes <- list()
  
  for (i in 1:n_lotes) {
    idx_inicio <- (i - 1) * batch_size + 1
    idx_fin <- min(i * batch_size, n_seqs)
    
    cat(sprintf(" -> Procesando lote de secuencias %d/%d (de %d a %d)...\n", 
                i, n_lotes, idx_inicio, idx_fin))
    
    # Conteo de k-meros para el lote actual usando Biostrings
    lote_dna <- dna_set[idx_inicio:idx_fin]
    kmer_counts <- oligonucleotideFrequency(lote_dna, width = k, as.prob = FALSE)
    
    # Convertir inmediatamente a matriz dispersa para liberar RAM
    lista_lotes[[i]] <- Matrix(kmer_counts, sparse = TRUE)
    
    # Forzar recolección de basura de memoria en R
    gc(verbose = FALSE)
  }
  
  cat("Concatenando lotes en una sola matriz dispersa...\n")
  matriz_final <- do.call(rbind, lista_lotes)
  return(matriz_final)
}

# 4. Generar la matriz dispersa de conteos
matriz_kmeros_conteo <- construir_matriz_kmeros(todas_secuencias, k = k_val, batch_size = 300)

cat(sprintf("\nMatriz generada: %d plásmidos x %d k-meros posibles.\n", 
            nrow(matriz_kmeros_conteo), ncol(matriz_kmeros_conteo)))

# 5. Filtrado de esparcidad (Pre-procesamiento y EDA - Unidad 1)
# Descartar k-meros con prevalencia extremadamente baja (presentes en < 1% de los plásmidos)
# o constante en casi todos (> 99%) para reducir columnas no informativas/ruido.

cat("\nAplicando filtro de prevalencia (0.01 < presencia < 0.99)...\n")

# Presencia binaria (1 si el k-mero aparece al menos 1 vez, 0 si no)
matriz_binaria <- matriz_kmeros_conteo > 0
frecuencia_aparicion <- colSums(matriz_binaria) / nrow(matriz_kmeros_conteo)

# Selección de k-meros informativos
kmeros_conservados <- fabric_cols <- which(frecuencia_aparicion >= 0.01 & frecuencia_aparicion <= 0.99)

matriz_filtrada <- matriz_kmeros_conteo[, kmeros_conservados]

cat(sprintf("Columnas reducidas de %d a %d k-meros significativos.\n", 
            ncol(matriz_kmeros_conteo), ncol(matriz_filtrada)))

# 6. Crear versión binarizada (Presencia / Ausencia) para pruebas de hipótesis
matriz_presencia_ausencia <- Matrix((matriz_filtrada > 0) * 1, sparse = TRUE)

# 7. Guardar objetos procesados
cat("\nGuardando matrices procesadas en 'data/processed/'...\n")
saveRDS(matriz_filtrada, "data/processed/matriz_kmeros_conteos.rds")
saveRDS(matriz_presencia_ausencia, "data/processed/matriz_kmeros_presencia.rds")
saveRDS(colnames(matriz_filtrada), "data/processed/lista_kmeros_filtrados.rds")

cat("\n====================================================\n")
cat(" Módulo 02 completado con éxito.\n")
cat(sprintf(" Archivos guardados: 'matriz_kmeros_conteos.rds' y 'matriz_kmeros_presencia.rds'\n"))
cat("====================================================\n")