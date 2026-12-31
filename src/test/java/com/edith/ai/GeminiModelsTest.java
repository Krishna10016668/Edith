package com.edith.ai;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import java.util.List;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.header;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.jsonPath;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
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
}
