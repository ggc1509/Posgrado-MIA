# ==============================================================================
# PARTE C: Mapeo Biológico de los Top Marcadores Bayesianos
# ==============================================================================
cat("3. Mapeando los Top 10 k-meros Bayesianos en secuencias de referencia...\n")

res_mod05 <- readRDS("data/processed/resultados_modelos_bayesianos.rds")
top10_kmeros <- head(res_mod05$coef_bayesianos, 10)
seqs_blee <- readDNAStringSet("data/raw/plasmidos_blee.fasta")

# Exportar los Top 10 k-meros en formato FASTA para inspección en NCBI BLAST
kmeros_dna <- DNAStringSet(top10_kmeros$kmero)
names(kmeros_dna) <- sprintf("Marcador_%02d_beta_%.2f_p_%.2e", 
                             1:10, top10_kmeros$beta_posterior, top10_kmeros$p_val)
writeXStringSet(kmeros_dna, "results/top10_marcadores_bayesianos.fasta")

# Buscar coordenadas exactas y contextos flanqueantes (60 pb) en los plásmidos BLEE
mapeo_contexto <- list()

for (i in 1:nrow(top10_kmeros)) {
  kmer_seq <- DNAString(top10_kmeros$kmero[i])
  hits <- vmatchPattern(kmer_seq, seqs_blee)
  n_plasmidos_con_hit <- sum(lengths(hits) > 0)
  
  primer_idx <- which(lengths(hits) > 0)[1]
  if (!is.na(primer_idx)) {
    pos_inicio <- start(hits[[primer_idx]])[1]
    ctx_ini <- max(1, pos_inicio - 25)
    ctx_fin <- min(width(seqs_blee[primer_idx]), pos_inicio + 34)
    secuencia_contexto <- as.character(subseq(seqs_blee[[primer_idx]], start = ctx_ini, end = ctx_fin))
    nombre_plasmido <- names(seqs_blee)[primer_idx]
  } else {
    secuencia_contexto <- NA
    nombre_plasmido <- NA
  }
  
  mapeo_contexto[[i]] <- tibble(
    ranking = i,
    kmero = top10_kmeros$kmero[i],
    beta_posterior = top10_kmeros$beta_posterior[i],
    plasmidos_blee_presentes = n_plasmidos_con_hit,
    ejemplo_plasmido = substr(nombre_plasmido, 1, 65),
    contexto_genomico_60pb = secuencia_contexto
  )
}

df_mapeo_biologico <- bind_rows(mapeo_contexto)

# Uso explícito de dplyr::select() para evitar conflicto con Biostrings/AnnotationDbi
print(df_mapeo_biologico %>% dplyr::select(ranking, kmero, beta_posterior, plasmidos_blee_presentes, contexto_genomico_60pb))

write.csv(df_mapeo_biologico, "results/mapeo_biologico_top10_kmeros.csv", row.names = FALSE)

cat("\n====================================================\n")
cat(" Módulo 06 completado con éxito. ¡Pipeline finalizado!\n")
cat(" Contexto genómico en: 'results/mapeo_biologico_top10_kmeros.csv'\n")
cat("====================================================\n")