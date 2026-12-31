package com.edith.ai;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonInclude;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Profile;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Native Google Gemini REST implementation of Spring AI's EmbeddingModel.
 * Active on the 'gemini' profile.
 *
 * Uses batchEmbedContents in batches of 50 (safely below Gemini's 100-item per-call limit)
 * with retry/backoff that honors Google's retryDelay header/body on HTTP 429 responses.
 */
@Component
@Profile("gemini")
public class GeminiEmbeddingModel implements EmbeddingModel {

    private static final Logger log = LoggerFactory.getLogger(GeminiEmbeddingModel.class);
    private static final int MAX_BATCH_SIZE = 50;
    private static final int MAX_RETRIES = 3;
    private static final long MAX_RETRY_WAIT_MS = 65_000L;
    private static final Pattern RETRY_DELAY_PATTERN =
            Pattern.compile("\"retryDelay\"\\s*:\\s*\"(\\d+(?:\\.\\d+)?)s\"|Please retry in\\s+(\\d+(?:\\.\\d+)?)s");

    private final RestClient restClient;
    private final String apiKey;
    private final String model;
    private final int dimensions;

    @Autowired
    public GeminiEmbeddingModel(
            @Value("${edith.gemini.base-url:https://generativelanguage.googleapis.com}") String baseUrl,
            @Value("${edith.gemini.api-key:}") String apiKey,
            @Value("${edith.gemini.embedding.model:gemini-embedding-001}") String model,
            @Value("${edith.gemini.embedding.dimensions:768}") int dimensions) {
        this(RestClient.builder(), baseUrl, apiKey, model, dimensions);
    }

    GeminiEmbeddingModel(
            RestClient.Builder restClientBuilder,
            String baseUrl,
            String apiKey,
            String model,
            int dimensions) {
        if (apiKey == null || apiKey.isBlank()) {
            throw new IllegalStateException(
                    "GEMINI_API_KEY is not set. Set the GEMINI_API_KEY environment variable or run with --spring.profiles.active=offline.");
        }
        if (dimensions <= 0) {
            throw new IllegalArgumentException("Embedding dimensions must be positive, got: " + dimensions);
        }
        this.restClient = restClientBuilder.baseUrl(baseUrl).build();
        this.apiKey = apiKey.trim();
        this.model = model.trim();
        this.dimensions = dimensions;
        log.info("Initialized GeminiEmbeddingModel with model '{}' ({} dimensions).", this.model, this.dimensions);
    }

    @Override
    public EmbeddingResponse call(EmbeddingRequest request) {
        List<String> instructions = request.getInstructions();
        if (instructions == null || instructions.isEmpty()) {
            return new EmbeddingResponse(List.of());
        }

        List<Embedding> allEmbeddings = new ArrayList<>(instructions.size());
        String modelResource = model.startsWith("models/") ? model : "models/" + model;

        for (int start = 0; start < instructions.size(); start += MAX_BATCH_SIZE) {
            int end = Math.min(start + MAX_BATCH_SIZE, instructions.size());
            List<EmbedContentItem> batchItems = new ArrayList<>(end - start);

            for (int i = start; i < end; i++) {
                String text = instructions.get(i) == null ? "" : instructions.get(i);
                batchItems.add(new EmbedContentItem(
                        modelResource,
                        new Content(List.of(new Part(text))),
                        dimensions
                ));
            }

            BatchEmbedResponse response = executeBatchWithRetry(new BatchEmbedRequest(batchItems));
            if (response == null || response.embeddings() == null || response.embeddings().size() != batchItems.size()) {
                throw new IllegalStateException("Gemini batchEmbedContents returned unexpected embedding count.");
            }

            for (int i = 0; i < response.embeddings().size(); i++) {
                float[] vector = toFloatArray(response.embeddings().get(i).values());
                allEmbeddings.add(new Embedding(vector, start + i));
            }
        }

        return new EmbeddingResponse(allEmbeddings);
    }

    @Override
    public float[] embed(Document document) {
        if (document == null || document.getText() == null) {
            return new float[dimensions];
        }
        return embed(document.getText());
    }

    @Override
    public float[] embed(String text) {
        EmbeddingResponse response = call(new EmbeddingRequest(List.of(text == null ? "" : text), null));
        if (response.getResults().isEmpty()) {
            return new float[dimensions];
        }
        return response.getResults().get(0).getOutput();
    }

    @Override
    public int dimensions() {
        return dimensions;
    }

    private BatchEmbedResponse executeBatchWithRetry(BatchEmbedRequest body) {
        int attempt = 0;
        while (true) {
            try {
                return restClient.post()
                        .uri("/v1beta/models/{model}:batchEmbedContents", model)
                        .header("x-goog-api-key", apiKey)
                        .contentType(MediaType.APPLICATION_JSON)
                        .body(body)
                        .retrieve()
                        .body(BatchEmbedResponse.class);
            } catch (HttpClientErrorException.TooManyRequests ex) {
                if (attempt >= MAX_RETRIES) {
                    throw ex;
                }
                attempt++;
                long backoffMs = parseRetryDelayMs(ex.getResponseBodyAsString(), attempt);
                log.warn("Gemini embedding rate limit (429); waiting {} ms before retry {}/{}.",
                        backoffMs, attempt, MAX_RETRIES);
                try {
                    Thread.sleep(backoffMs);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw ex;
                }
            }
        }
    }

    static long parseRetryDelayMs(String body, int attempt) {
        if (body != null && !body.isBlank()) {
            Matcher matcher = RETRY_DELAY_PATTERN.matcher(body);
            if (matcher.find()) {
                String secondsStr = matcher.group(1) != null ? matcher.group(1) : matcher.group(2);
                try {
                    double seconds = Double.parseDouble(secondsStr);
                    long waitMs = (long) Math.ceil(seconds * 1000.0) + 1000L;
                    return Math.min(Math.max(waitMs, 1000L), MAX_RETRY_WAIT_MS);
                } catch (NumberFormatException ignored) {
                    // Fall back to default exponential backoff below
                }
            }
        }
        return Math.min(5000L * attempt, MAX_RETRY_WAIT_MS);
    }

    private float[] toFloatArray(List<Double> values) {
        if (values == null) {
            return new float[dimensions];
        }
        float[] vector = new float[values.size()];
        for (int i = 0; i < values.size(); i++) {
            vector[i] = values.get(i).floatValue();
        }
        return vector;
    }

    record BatchEmbedRequest(List<EmbedContentItem> requests) {}

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record EmbedContentItem(String model, Content content, Integer outputDimensionality) {}

    record Content(List<Part> parts) {}

    record Part(String text) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    record BatchEmbedResponse(List<EmbeddingValues> embeddings) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    record EmbeddingValues(List<Double> values) {}
}
