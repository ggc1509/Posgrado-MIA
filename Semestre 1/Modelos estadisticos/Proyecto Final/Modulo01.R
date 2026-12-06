# ==============================================================================
# Módulo 01: Adquisición y Curaduría de Secuencias Genómicas desde NCBI
# Proyecto: Identificación de patrones de k-meros en plásmidos de enterobacterias
# Germán Godínez Cardoza
# 
# ==============================================================================

# 1. Cargar librerías necesarias
suppressPackageStartupMessages({
  library(rentrez)
  library(Biostrings)
  library(tidyverse)
})

# Fijar semilla para reproducibilidad en el muestreo
set.seed(42)

# 2. Crear estructura de carpetas del proyecto automáticamente
dir.create("data/raw", recursive = TRUE, showWarnings = FALSE)
dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)
dir.create("scripts", recursive = TRUE, showWarnings = FALSE)

cat("====================================================\n")
cat(" Iniciando Módulo 01: Descarga de Datos de NCBI\n")
cat("====================================================\n\n")

# 3. Definición de búsquedas en NCBI (Nuccore)
# Grupo 1: Plásmidos asociados a mecanismos BLEE
query_blee <- '("Enterobacteriaceae"[Organism] OR "Escherichia coli"[Organism] OR "Klebsiella pneumoniae"[Organism] OR "Salmonella"[Organism] OR "Enterobacter"[Organism]) AND "plasmid"[Filter] AND ("CTX-M" OR "SHV" OR "TEM" OR "extended spectrum beta-lactamase") AND "complete sequence"[Title]'

# Grupo 2: Plásmidos Control (Sin registros explícitos de resistencia a BLEE)
query_control <- '("Enterobacteriaceae"[Organism] OR "Escherichia coli"[Organism] OR "Klebsiella pneumoniae"[Organism] OR "Salmonella"[Organism] OR "Enterobacter"[Organism]) AND "plasmid"[Filter] NOT ("beta-lactamase" OR "carbapenemase" OR "resistance" OR "CTX-M" OR "SHV" OR "TEM") AND "complete sequence"[Title]'

# API Key (Opcional: Si tienes clave de NCBI, colócala aquí entre comillas para mayor velocidad)
ncbi_api_key <- NULL 

# 4. Ejecutar las búsquedas
cat("Buscando identificadores en NCBI nuccore...\n")
search_blee <- entrez_search(db = "nuccore", term = query_blee, retmax = 5000, api_key = ncbi_api_key)
search_control <- entrez_search(db = "nuccore", term = query_control, retmax = 5000, api_key = ncbi_api_key)

cat(sprintf("IDs encontrados -> BLEE: %d | Control: %d\n", search_blee$count, search_control$count))

# 5. Muestreo aleatorio estratificado (1,500 por grupo = 3,000 secuencias)
n_muestras <- 1500
ids_blee <- sample(search_blee$ids, min(n_muestras, length(search_blee$ids)))
ids_control <- sample(search_control$ids, min(n_muestras, length(search_control$ids)))

# 6. Función de descarga robusta por lotes (batch processing)
descargar_fasta_lotes <- function(ids, file_path, batch_size = 200, api_key = NULL) {
  if (file.exists(file_path)) unlink(file_path) # Reiniciar archivo previo si existe
  
  n_total <- length(ids)
  n_lotes <- ceiling(n_total / batch_size)
  cat(sprintf("-> Descargando %d secuencias a '%s' (%d lotes)...\n", n_total, file_path, n_lotes))
  
  for (i in 1:n_lotes) {
    idx_inicio <- (i - 1) * batch_size + 1
    idx_fin <- min(i * batch_size, n_total)
    lote_ids <- ids[idx_inicio:idx_fin]
    
    tryCatch({
      fasta_chunk <- entrez_fetch(db = "nuccore", id = lote_ids, rettype = "fasta", retmode = "text", api_key = api_key)
      cat(fasta_chunk, file = file_path, append = TRUE)
      cat(sprintf("   Lote %d/%d completado (%d secuencias).\n", i, n_lotes, length(lote_ids)))
    }, error = function(e) {
      warning(sprintf("   Error al descargar lote %d: %s", i, e$message))
    })
    
    # Pausa respetuosa para evitar bloqueos de API (0.3s con API Key, 0.5s sin ella)
    Sys.sleep(ifelse(is.null(api_key), 0.5, 0.3))
  }
}

# 7. Descargar secuencias FASTA
descargar_fasta_lotes(ids_blee, "data/raw/plasmidos_blee.fasta", batch_size = 200, api_key = ncbi_api_key)
descargar_fasta_lotes(ids_control, "data/raw/plasmidos_control.fasta", batch_size = 200, api_key = ncbi_api_key)

# 8. Carga, curaduría rápida y exportación de metadatos iniciales
cat("\nProcesando metadatos iniciales...\n")
seqs_blee <- readDNAStringSet("data/raw/plasmidos_blee.fasta")
seqs_control <- readDNAStringSet("data/raw/plasmidos_control.fasta")

df_metadata <- bind_rows(
  tibble(id = names(seqs_blee), longitud = width(seqs_blee), clase = 1, etiqueta = "BLEE"),
  tibble(id = names(seqs_control), longitud = width(seqs_control), clase = 0, etiqueta = "Control")
)

# Guardar metadatos procesados en formato RDS para uso directo en los siguientes módulos
saveRDS(df_metadata, "data/processed/metadata_inicial.rds")

cat("\n====================================================\n")
cat(" Módulo 01 completado con éxito.\n")
cat(sprintf(" Total de secuencias descargadas: %d\n", nrow(df_metadata)))
cat(" Metadatos guardados en: 'data/processed/metadata_inicial.rds'\n")
#cat("====================================================\n")get

