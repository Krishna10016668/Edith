package com.edith.ai;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.RestClient;

import java.nio.file.Path;
import java.util.List;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.header;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.jsonPath;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withStatus;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

@DisplayName("Gemini Chat & Embedding Model Unit Tests")
class GeminiModelsTest {

    @Test
    @DisplayName("GeminiChatModel rejects blank API key on initialization")
    void chatModelRejectsBlankApiKey() {
        assertThrows(IllegalStateException.class, () ->
                new GeminiChatModel(RestClient.builder(), "https://example.test", "   ", "gemini-3.5-flash-lite", 0.2));
    }

    @Test
    @DisplayName("GeminiEmbeddingModel rejects blank API key on initialization")
    void embeddingModelRejectsBlankApiKey() {
        assertThrows(IllegalStateException.class, () ->
                new GeminiEmbeddingModel(RestClient.builder(), "https://example.test", "", "gemini-embedding-001", 768));
    }

    @Test
    @DisplayName("GeminiChatModel sends systemInstruction and extracts candidate text")
    void chatModelSendsGenerateContentAndParsesReply() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(header("x-goog-api-key", "test-key"))
                .andExpect(jsonPath("$.systemInstruction.parts[0].text").value("Answer strictly from context."))
                .andExpect(jsonPath("$.contents[0].role").value("user"))
                .andExpect(jsonPath("$.contents[0].parts[0].text").value("What is thrashing?"))
                .andRespond(withSuccess("""
                        {
                          "candidates": [
                            {
                              "content": {
                                "role": "model",
                                "parts": [
                                  { "text": "Based on [Page 41], thrashing is excessive paging activity." }
                                ]
                              }
                            }
                          ]
                        }
                        """, MediaType.APPLICATION_JSON));

        GeminiChatModel chatModel = new GeminiChatModel(
                builder, "https://generativelanguage.googleapis.com", "test-key", "gemini-3.5-flash-lite", 0.2);

        Prompt prompt = new Prompt(List.of(
                new SystemMessage("Answer strictly from context."),
                new UserMessage("What is thrashing?")
        ));
        ChatResponse response = chatModel.call(prompt);

        assertEquals("Based on [Page 41], thrashing is excessive paging activity.",
                response.getResult().getOutput().getText());
        server.verify();
    }

    @Test
    @DisplayName("GeminiEmbeddingModel batches >50 inputs across multiple batchEmbedContents calls")
    void embeddingModelBatchesRequests() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        StringBuilder firstBatchResponse = new StringBuilder("{\"embeddings\":[");
        for (int i = 0; i < 50; i++) {
            if (i > 0) firstBatchResponse.append(",");
            firstBatchResponse.append("{\"values\":[0.1,0.2,0.3]}");
        }
        firstBatchResponse.append("]}");

        String secondBatchResponse = "{\"embeddings\":[{\"values\":[0.4,0.5,0.6]},{\"values\":[0.7,0.8,0.9]}]}";

        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(header("x-goog-api-key", "test-key"))
                .andExpect(jsonPath("$.requests.length()").value(50))
                .andExpect(jsonPath("$.requests[0].model").value("models/gemini-embedding-001"))
                .andExpect(jsonPath("$.requests[0].outputDimensionality").value(768))
                .andRespond(withSuccess(firstBatchResponse.toString(), MediaType.APPLICATION_JSON));

        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(header("x-goog-api-key", "test-key"))
                .andExpect(jsonPath("$.requests.length()").value(2))
                .andRespond(withSuccess(secondBatchResponse, MediaType.APPLICATION_JSON));

        GeminiEmbeddingModel embeddingModel = new GeminiEmbeddingModel(
                builder, "https://generativelanguage.googleapis.com", "test-key", "gemini-embedding-001", 768);

        List<String> inputs = IntStream.range(0, 52).mapToObj(i -> "chunk " + i).toList();
        EmbeddingResponse response = embeddingModel.call(new EmbeddingRequest(inputs, null));

        assertEquals(52, response.getResults().size());
        assertEquals(0.4f, response.getResults().get(50).getOutput()[0], 1e-6f);
        assertEquals(0.9f, response.getResults().get(51).getOutput()[2], 1e-6f);
        assertEquals(51, response.getResults().get(51).getIndex());
        server.verify();
    }

    @Test
    @DisplayName("GeminiEmbeddingModel parses retryDelay from HTTP 429 response body")
    void parsesRetryDelayFrom429Body() {
        String bodyWithJson = """
                { "error": { "details": [ { "retryDelay": "27s" } ] } }
                """;
        assertEquals(28_000L, GeminiEmbeddingModel.parseRetryDelayMs(bodyWithJson, 1));

        String bodyWithMessage = "Please retry in 12.4s.";
        assertEquals(13_400L, GeminiEmbeddingModel.parseRetryDelayMs(bodyWithMessage, 1));

        assertEquals(5_000L, GeminiEmbeddingModel.parseRetryDelayMs("", 1));
    }

    @Test
    @DisplayName("GeminiEmbeddingModel fails fast on daily quota 429 without retrying")
    void failsFastOnDailyQuota429() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        String dailyQuotaBody = """
                {
                  "error": {
                    "code": 429,
                    "message": "Embed content requests per day limit exceeded. Please retry in 23h9m37s.",
                    "details": [
                      {
                        "violations": [
                          { "quotaId": "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier" }
                        ]
                      },
                      { "retryDelay": "83377s" }
                    ]
                  }
                }
                """;

        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withStatus(HttpStatus.TOO_MANY_REQUESTS)
                        .contentType(MediaType.APPLICATION_JSON)
                        .body(dailyQuotaBody));

        GeminiEmbeddingModel embeddingModel = new GeminiEmbeddingModel(
                builder, "https://generativelanguage.googleapis.com", "test-key", "gemini-embedding-001", 768);

        assertTrue(GeminiEmbeddingModel.isDailyQuotaExceeded(dailyQuotaBody));
        assertTrue(GeminiEmbeddingModel.isRetryDelayTooLong(dailyQuotaBody));
        assertThrows(HttpClientErrorException.TooManyRequests.class,
                () -> embeddingModel.call(new EmbeddingRequest(List.of("hello"), null)));
        server.verify();
    }

    @Test
    @DisplayName("GeminiEmbeddingModel fails fast when retryDelay exceeds max wait cap")
    void failsFastOnLongRetryDelay429() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        String longDelayBody = """
                { "error": { "code": 429, "details": [ { "retryDelay": "120s" } ] } }
                """;

        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withStatus(HttpStatus.TOO_MANY_REQUESTS)
                        .contentType(MediaType.APPLICATION_JSON)
                        .body(longDelayBody));

        GeminiEmbeddingModel embeddingModel = new GeminiEmbeddingModel(
                builder, "https://generativelanguage.googleapis.com", "test-key", "gemini-embedding-001", 768);

        assertFalse(GeminiEmbeddingModel.isDailyQuotaExceeded(longDelayBody));
        assertTrue(GeminiEmbeddingModel.isRetryDelayTooLong(longDelayBody));
        assertThrows(HttpClientErrorException.TooManyRequests.class,
                () -> embeddingModel.call(new EmbeddingRequest(List.of("hello"), null)));
        server.verify();
    }

    @Test
    @DisplayName("GeminiEmbeddingModel deduplicates identical inputs and caches across calls")
    void cachesAndDeduplicatesEmbeddings() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        // Expect ONLY 1 HTTP call with 2 unique items despite 3 inputs on first call + 3 inputs on second call.
        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(jsonPath("$.requests.length()").value(2))
                .andRespond(withSuccess("""
                        {
                          "embeddings": [
                            { "values": [1.0, 2.0] },
                            { "values": [3.0, 4.0] }
                          ]
                        }
                        """, MediaType.APPLICATION_JSON));

        GeminiEmbeddingModel embeddingModel = new GeminiEmbeddingModel(
                builder, "https://generativelanguage.googleapis.com", "test-key", "gemini-embedding-001", 2);

        EmbeddingResponse first = embeddingModel.call(new EmbeddingRequest(List.of("alpha", "beta", "alpha"), null));
        assertEquals(3, first.getResults().size());
        assertArrayEquals(new float[]{1.0f, 2.0f}, first.getResults().get(0).getOutput(), 1e-6f);
        assertArrayEquals(new float[]{3.0f, 4.0f}, first.getResults().get(1).getOutput(), 1e-6f);
        assertArrayEquals(new float[]{1.0f, 2.0f}, first.getResults().get(2).getOutput(), 1e-6f);
        assertEquals(2, first.getResults().get(2).getIndex());

        // Second call should be served completely from cache with zero HTTP calls.
        EmbeddingResponse second = embeddingModel.call(new EmbeddingRequest(List.of("beta", "alpha"), null));
        assertEquals(2, second.getResults().size());
        assertArrayEquals(new float[]{3.0f, 4.0f}, second.getResults().get(0).getOutput(), 1e-6f);
        assertArrayEquals(new float[]{1.0f, 2.0f}, second.getResults().get(1).getOutput(), 1e-6f);
        server.verify();
    }

    @Test
    @DisplayName("GeminiEmbeddingModel persists successful batches even if a subsequent batch hits 429")
    void persistsPartialBatchBeforeLater429(@TempDir Path tempDir) {
        Path cacheFile = tempDir.resolve("embeddings.bin");
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        StringBuilder firstBatchResponse = new StringBuilder("{\"embeddings\":[");
        for (int i = 0; i < 50; i++) {
            if (i > 0) firstBatchResponse.append(",");
            firstBatchResponse.append("{\"values\":[").append(i).append(".0,1.0]}");
        }
        firstBatchResponse.append("]}");

        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(jsonPath("$.requests.length()").value(50))
                .andRespond(withSuccess(firstBatchResponse.toString(), MediaType.APPLICATION_JSON));

        server.expect(requestTo("https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(jsonPath("$.requests.length()").value(1))
                .andRespond(withStatus(HttpStatus.TOO_MANY_REQUESTS)
                        .contentType(MediaType.APPLICATION_JSON)
                        .body("{\"error\":{\"message\":\"requests per day limit exceeded\",\"details\":[{\"retryDelay\":\"3600s\"}]}}"));

        GeminiEmbeddingModel model1 = new GeminiEmbeddingModel(
                builder,
                "https://generativelanguage.googleapis.com",
                "test-key",
                "gemini-embedding-001",
                2,
                new EmbeddingCache(cacheFile, 100));

        List<String> inputs = IntStream.range(0, 51).mapToObj(i -> "item-" + i).toList();
        assertThrows(HttpClientErrorException.TooManyRequests.class,
                () -> model1.call(new EmbeddingRequest(inputs, null)));
        server.verify();

        // Reload cache from disk in a fresh instance: first 50 items should already be cached!
        EmbeddingCache reloaded = new EmbeddingCache(cacheFile, 100);
        assertEquals(50, reloaded.size());
        String key0 = EmbeddingCache.computeKey("models/gemini-embedding-001", 2, "item-0");
        String key49 = EmbeddingCache.computeKey("models/gemini-embedding-001", 2, "item-49");
        String key50 = EmbeddingCache.computeKey("models/gemini-embedding-001", 2, "item-50");
        assertArrayEquals(new float[]{0.0f, 1.0f}, reloaded.get(key0), 1e-6f);
        assertArrayEquals(new float[]{49.0f, 1.0f}, reloaded.get(key49), 1e-6f);
        assertNull(reloaded.get(key50));
    }

    @Test
    @DisplayName("EmbeddingCache evicts least-recently-used entries when capacity is exceeded")
    void embeddingCacheEvictsLru() {
        EmbeddingCache cache = new EmbeddingCache(null, 2);
        cache.put("k1", new float[]{1.0f});
        cache.put("k2", new float[]{2.0f});
        // Touch k1 so k2 becomes least-recently-used
        assertArrayEquals(new float[]{1.0f}, cache.get("k1"), 1e-6f);
        cache.put("k3", new float[]{3.0f});

        assertEquals(2, cache.size());
        assertArrayEquals(new float[]{1.0f}, cache.get("k1"), 1e-6f);
        assertNull(cache.get("k2"));
        assertArrayEquals(new float[]{3.0f}, cache.get("k3"), 1e-6f);
    }
}
