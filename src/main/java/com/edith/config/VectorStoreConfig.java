package com.edith.config;

import com.edith.ai.LocalFallbackEmbeddingModel;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.vectorstore.SimpleVectorStore;
import org.springframework.ai.vectorstore.SimpleVectorStoreContent;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import java.util.List;

/**
 * Spring configuration providing an in-memory SimpleVectorStore bean with batched indexing.
 *
 * Spring AI 1.0.0-M6's default SimpleVectorStore.doAdd() calls embeddingModel.embed(document)
 * one document at a time, which rapidly hits free-tier RPM limits (e.g. Gemini's 100 req/min).
 * BatchingSimpleVectorStore overrides doAdd() to invoke EmbeddingModel.call(EmbeddingRequest)
 * in a single batched call (letting providers like Gemini use batchEmbedContents).
 */
@Configuration
public class VectorStoreConfig {

    @Bean
    public VectorStore vectorStore(EmbeddingModel embeddingModel) {
        return new BatchingSimpleVectorStore(SimpleVectorStore.builder(embeddingModel), embeddingModel);
    }

    static class BatchingSimpleVectorStore extends SimpleVectorStore {

        private static final Logger log = LoggerFactory.getLogger(BatchingSimpleVectorStore.class);
        private final EmbeddingModel batchEmbeddingModel;

        BatchingSimpleVectorStore(SimpleVectorStoreBuilder builder, EmbeddingModel batchEmbeddingModel) {
            super(builder);
            this.batchEmbeddingModel = batchEmbeddingModel;
        }

        @Override
        public void doAdd(List<Document> documents) {
            if (documents == null || documents.isEmpty()) {
                return;
            }
            List<String> texts = documents.stream()
                    .map(doc -> doc.getText() == null ? "" : doc.getText())
                    .toList();

            log.info("Batch-embedding {} documents via {}.",
                    documents.size(), batchEmbeddingModel.getClass().getSimpleName());

            EmbeddingResponse response;
            String indexedProvider = null;
            if (batchEmbeddingModel instanceof LocalFallbackEmbeddingModel fallbackModel) {
                LocalFallbackEmbeddingModel.BatchResult batchResult = fallbackModel.indexBatch(texts);
                response = batchResult.response();
                indexedProvider = batchResult.provider();
                if (batchResult.fallbackUsed()) {
                    log.info("Indexed {} documents using local lexical embedding fallback.", documents.size());
                }
            } else {
                response = batchEmbeddingModel.call(new EmbeddingRequest(texts, null));
            }

            List<Embedding> results = response.getResults();
            if (results == null || results.size() != documents.size()) {
                int returned = results == null ? 0 : results.size();
                throw new IllegalStateException(
                        "EmbeddingModel returned " + returned + " embeddings for " + documents.size() + " documents.");
            }

            for (Embedding embedding : results) {
                int idx = embedding.getIndex();
                Document doc = documents.get(idx);
                SimpleVectorStoreContent content = new SimpleVectorStoreContent(
                        doc.getId(), doc.getText(), doc.getMetadata(), embedding.getOutput());
                this.store.put(doc.getId(), content);
            }

            if (indexedProvider != null && batchEmbeddingModel instanceof LocalFallbackEmbeddingModel fallbackModel) {
                fallbackModel.setActiveIndexProvider(indexedProvider);
            }
        }
    }
}
