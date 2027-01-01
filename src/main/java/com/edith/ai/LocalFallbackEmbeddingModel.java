package com.edith.ai;

import com.edith.exception.EmbeddingProviderMismatchException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.web.client.RestClientException;

import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * EmbeddingModel wrapper that falls back from a primary provider (Gemini) to
 * DeterministicLocalEmbeddingModel during document indexing while strictly preventing
 * incompatible vector spaces from being mixed.
 *
 * This allows PDF indexing and Groq/Gemini chat Q&A to continue working even when
 * Gemini's daily embedding quota is exhausted.
 */
public class LocalFallbackEmbeddingModel implements EmbeddingModel {

    private static final Logger log = LoggerFactory.getLogger(LocalFallbackEmbeddingModel.class);
    static final String PRIMARY_PROVIDER = "gemini";
    static final String LOCAL_PROVIDER = "local";

    private final EmbeddingModel primary;
    private final EmbeddingModel fallback;
    private final AtomicReference<String> activeIndexProvider;

    public LocalFallbackEmbeddingModel(EmbeddingModel primary, EmbeddingModel fallback) {
        this.primary = Objects.requireNonNull(primary, "primary EmbeddingModel must not be null");
        this.fallback = Objects.requireNonNull(fallback, "fallback EmbeddingModel must not be null");
        this.activeIndexProvider = new AtomicReference<>(PRIMARY_PROVIDER);
        log.info("Initialized LocalFallbackEmbeddingModel (primary='{}', fallback='{}').",
                PRIMARY_PROVIDER, LOCAL_PROVIDER);
    }

    public record BatchResult(EmbeddingResponse response, String provider, boolean fallbackUsed) {}

    /**
     * Embeds an entire document batch consistently using either Gemini or local lexical embeddings.
     * Does not update activeIndexProvider until the caller commits the vectors to the store.
     */
    public BatchResult indexBatch(List<String> texts) {
        EmbeddingRequest request = new EmbeddingRequest(texts, null);
        try {
            EmbeddingResponse response = primary.call(request);
            return new BatchResult(response, PRIMARY_PROVIDER, false);
        } catch (RestClientException | IllegalStateException primaryEx) {
            log.warn("Primary embedding provider '{}' failed while indexing {} chunks ({}); "
                            + "falling back to local lexical embeddings for the full document.",
                    PRIMARY_PROVIDER, texts.size(), FallbackChatModel.safeErrorSummary(primaryEx));
            try {
                EmbeddingResponse fallbackResponse = fallback.call(request);
                return new BatchResult(fallbackResponse, LOCAL_PROVIDER, true);
            } catch (RuntimeException fallbackEx) {
                if (fallbackEx != primaryEx) {
                    fallbackEx.addSuppressed(primaryEx);
                }
                throw fallbackEx;
            }
        }
    }

    public void setActiveIndexProvider(String provider) {
        activeIndexProvider.set(LOCAL_PROVIDER.equals(provider) ? LOCAL_PROVIDER : PRIMARY_PROVIDER);
    }

    public String getActiveIndexProvider() {
        return activeIndexProvider.get();
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
        if (LOCAL_PROVIDER.equals(activeIndexProvider.get())) {
            return fallback.call(request);
        }
        try {
            return primary.call(request);
        } catch (RestClientException | IllegalStateException primaryEx) {
            throw new EmbeddingProviderMismatchException(
                    "Gemini embeddings failed while searching a document indexed with Gemini embeddings. "
                            + "Click 'Re-index Document' to rebuild the index with local lexical embeddings, "
                            + "or wait and try again.",
                    primaryEx
            );
        }
    }

    @Override
    public float[] embed(Document document) {
        if (document == null || document.getText() == null) {
            return new float[Math.max(0, dimensions())];
        }
        return embed(document.getText());
    }

    @Override
    public float[] embed(String text) {
        EmbeddingResponse response = call(new EmbeddingRequest(List.of(text == null ? "" : text), null));
        if (response.getResults().isEmpty()) {
            return new float[Math.max(0, dimensions())];
        }
        return response.getResults().get(0).getOutput();
    }

    @Override
    public int dimensions() {
        return LOCAL_PROVIDER.equals(activeIndexProvider.get())
                ? fallback.dimensions()
                : primary.dimensions();
    }
}
