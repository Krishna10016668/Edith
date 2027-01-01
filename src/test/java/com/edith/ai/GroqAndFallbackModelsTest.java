package com.edith.ai;

import com.edith.config.VectorStoreConfig;
import com.edith.exception.EmbeddingProviderMismatchException;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.metadata.ChatResponseMetadata;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.Embedding;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.header;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.jsonPath;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

@DisplayName("Groq Chat Model & Gemini-to-Groq Fallback Unit Tests")
class GroqAndFallbackModelsTest {

    @Test
    @DisplayName("GroqChatModel rejects blank API key on initialization")
    void groqChatRejectsBlankApiKey() {
        assertThrows(IllegalStateException.class, () ->
                new GroqChatModel(RestClient.builder(), "https://api.groq.com/openai/v1", "   ", "openai/gpt-oss-120b", 0.2));
    }

    @Test
    @DisplayName("GroqChatModel sends OpenAI-compatible payload, normalizes /v1 base URL, and sets metadata")
    void groqChatSendsRequestAndParsesResponse() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        server.expect(requestTo("https://api.groq.com/openai/v1/chat/completions"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(header(HttpHeaders.AUTHORIZATION, "Bearer gsk-test-key"))
                .andExpect(jsonPath("$.model").value("openai/gpt-oss-120b"))
                .andExpect(jsonPath("$.temperature").value(0.2))
                .andExpect(jsonPath("$.messages[0].role").value("system"))
                .andExpect(jsonPath("$.messages[0].content").value("Answer strictly from context."))
                .andExpect(jsonPath("$.messages[1].role").value("user"))
                .andExpect(jsonPath("$.messages[1].content").value("What is paging?"))
                .andRespond(withSuccess("""
                        {
                          "choices": [
                            {
                              "message": {
                                "role": "assistant",
                                "content": "Based on [Page 3], paging avoids contiguous allocation."
                              }
                            }
                          ]
                        }
                        """, MediaType.APPLICATION_JSON));

        GroqChatModel chatModel = new GroqChatModel(
                builder, "https://api.groq.com/openai/v1/", "gsk-test-key", "openai/gpt-oss-120b", 0.2);

        ChatResponse response = chatModel.call(new Prompt(List.of(
                new SystemMessage("Answer strictly from context."),
                new UserMessage("What is paging?")
        )));

        assertEquals("Based on [Page 3], paging avoids contiguous allocation.",
                response.getResult().getOutput().getText());
        assertEquals("groq", response.getMetadata().get("provider"));
        assertEquals(false, response.getMetadata().get("fallbackUsed"));
        assertEquals("openai/gpt-oss-120b", response.getMetadata().getModel());
        server.verify();
    }

    @Test
    @DisplayName("GroqChatModel handles empty choices cleanly")
    void groqChatHandlesEmptyChoices() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();

        server.expect(requestTo("https://api.groq.com/openai/v1/chat/completions"))
                .andRespond(withSuccess("{\"choices\":[]}", MediaType.APPLICATION_JSON));

        GroqChatModel chatModel = new GroqChatModel(
                builder, "https://api.groq.com/openai/v1", "gsk-test-key", "openai/gpt-oss-120b", 0.2);

        ChatResponse response = chatModel.call(new Prompt(List.of(new UserMessage("Hello?"))));
        assertTrue(response.getResult().getOutput().getText().contains("does not contain sufficient information"));
        server.verify();
    }

    @Test
    @DisplayName("FallbackChatModel returns primary response when Gemini succeeds")
    void fallbackChatUsesPrimaryWhenHealthy() {
        StubChatModel gemini = new StubChatModel("gemini", "gemini-3.5-flash-lite", "From Gemini", null);
        StubChatModel groq = new StubChatModel("groq", "openai/gpt-oss-120b", "From Groq", null);

        FallbackChatModel fallbackModel = new FallbackChatModel(gemini, "gemini", groq, "groq");
        ChatResponse response = fallbackModel.call(new Prompt(List.of(new UserMessage("Hi"))));

        assertEquals("From Gemini", response.getResult().getOutput().getText());
        assertEquals("gemini", response.getMetadata().get("provider"));
        assertEquals(false, response.getMetadata().get("fallbackUsed"));
        assertEquals(1, gemini.calls);
        assertEquals(0, groq.calls);
    }

    @Test
    @DisplayName("FallbackChatModel switches to Groq on 429 or network errors")
    void fallbackChatSwitchesToGroqOnPrimaryFailure() {
        RuntimeException rateLimit = HttpClientErrorException.create(
                HttpStatus.TOO_MANY_REQUESTS, "Too Many Requests", HttpHeaders.EMPTY, new byte[0], StandardCharsets.UTF_8);
        StubChatModel gemini = new StubChatModel("gemini", "gemini-3.5-flash-lite", null, rateLimit);
        StubChatModel groq = new StubChatModel("groq", "openai/gpt-oss-120b", "From Groq fallback", null);

        FallbackChatModel fallbackModel = new FallbackChatModel(gemini, "gemini", groq, "groq");
        ChatResponse response = fallbackModel.call(new Prompt(List.of(new UserMessage("Hi"))));

        assertEquals("From Groq fallback", response.getResult().getOutput().getText());
        assertEquals("groq", response.getMetadata().get("provider"));
        assertEquals(true, response.getMetadata().get("fallbackUsed"));
        assertEquals("openai/gpt-oss-120b", response.getMetadata().getModel());
        assertEquals(1, gemini.calls);
        assertEquals(1, groq.calls);

        StubChatModel failingGeminiNet = new StubChatModel("gemini", "gemini-3.5-flash-lite", null,
                new ResourceAccessException("Connection timed out"));
        StubChatModel groq2 = new StubChatModel("groq", "openai/gpt-oss-120b", "Recovered", null);
        ChatResponse recovered = new FallbackChatModel(failingGeminiNet, "gemini", groq2, "groq")
                .call(new Prompt(List.of(new UserMessage("Retry"))));
        assertEquals("Recovered", recovered.getResult().getOutput().getText());
        assertEquals(true, recovered.getMetadata().get("fallbackUsed"));
    }

    @Test
    @DisplayName("FallbackChatModel preserves fallback exception and attaches primary as suppressed when both fail")
    void fallbackChatRetainsBothFailures() {
        RuntimeException primaryErr = new ResourceAccessException("Gemini unreachable");
        RuntimeException fallbackErr = HttpClientErrorException.create(
                HttpStatus.TOO_MANY_REQUESTS, "Too Many Requests", HttpHeaders.EMPTY, new byte[0], StandardCharsets.UTF_8);

        FallbackChatModel fallbackModel = new FallbackChatModel(
                new StubChatModel("gemini", "gemini-3.5-flash-lite", null, primaryErr), "gemini",
                new StubChatModel("groq", "openai/gpt-oss-120b", null, fallbackErr), "groq");

        HttpClientErrorException.TooManyRequests thrown = assertThrows(
                HttpClientErrorException.TooManyRequests.class,
                () -> fallbackModel.call(new Prompt(List.of(new UserMessage("Hi")))));

        assertSame(fallbackErr, thrown);
        assertEquals(1, thrown.getSuppressed().length);
        assertSame(primaryErr, thrown.getSuppressed()[0]);
    }

    @Test
    @DisplayName("LocalFallbackEmbeddingModel falls back to local embeddings on Gemini 429 and pins queries to local")
    void localFallbackEmbeddingPinsQueriesAfterFallbackIndex() {
        RuntimeException quotaErr = HttpClientErrorException.create(
                HttpStatus.TOO_MANY_REQUESTS, "Too Many Requests", HttpHeaders.EMPTY, new byte[0], StandardCharsets.UTF_8);
        StubEmbeddingModel gemini = new StubEmbeddingModel(new float[]{1.0f, 0.0f}, quotaErr);
        DeterministicLocalEmbeddingModel local = new DeterministicLocalEmbeddingModel();

        LocalFallbackEmbeddingModel fallbackEmbedding = new LocalFallbackEmbeddingModel(gemini, local);
        VectorStore vectorStore = new VectorStoreConfig().vectorStore(fallbackEmbedding);

        vectorStore.add(List.of(
                new Document("c1", "Virtual memory maps virtual addresses to physical frames.", Map.of("pageNumber", 1)),
                new Document("c2", "Paging eliminates external fragmentation.", Map.of("pageNumber", 2))
        ));

        assertEquals("local", fallbackEmbedding.getActiveIndexProvider());
        assertEquals(1, gemini.calls);

        // Even if Gemini recovers later, queries against the local-indexed document MUST stay on local.
        gemini.failure = null;
        List<Document> matches = vectorStore.similaritySearch(SearchRequest.builder()
                .query("virtual memory")
                .topK(2)
                .similarityThreshold(0.0)
                .build());

        assertEquals(2, matches.size());
        assertEquals(1, gemini.calls, "Query must NOT switch back to Gemini for a locally-indexed document");
    }

    @Test
    @DisplayName("LocalFallbackEmbeddingModel throws EmbeddingProviderMismatchException instead of mixing spaces on search")
    void localFallbackEmbeddingRefusesMixedSpaceSearch() {
        StubEmbeddingModel gemini = new StubEmbeddingModel(new float[]{1.0f, 0.0f}, null);
        DeterministicLocalEmbeddingModel local = new DeterministicLocalEmbeddingModel();

        LocalFallbackEmbeddingModel fallbackEmbedding = new LocalFallbackEmbeddingModel(gemini, local);
        VectorStore vectorStore = new VectorStoreConfig().vectorStore(fallbackEmbedding);

        vectorStore.add(List.of(
                new Document("c1", "Encapsulation hides internal state.", Map.of("pageNumber", 1))
        ));
        assertEquals("gemini", fallbackEmbedding.getActiveIndexProvider());

        gemini.failure = new ResourceAccessException("Gemini timeout");

        EmbeddingProviderMismatchException ex = assertThrows(
                EmbeddingProviderMismatchException.class,
                () -> vectorStore.similaritySearch(SearchRequest.builder()
                        .query("encapsulation")
                        .topK(1)
                        .similarityThreshold(0.0)
                        .build()));

        assertTrue(ex.getMessage().contains("Re-index Document"));
    }

    @Test
    @DisplayName("AiProviderConfig wires Gemini-only, Gemini+Groq chat fallback, local embedding fallback, Groq-only, and rejects missing keys")
    void aiProviderConfigWiringMatrix() {
        AiProviderConfig config = new AiProviderConfig();

        // 1. Gemini only (no local embedding fallback)
        ChatModel geminiOnlyChat = config.geminiProfileChatModel(
                "https://generativelanguage.googleapis.com", "gem-key", "gemini-3.5-flash-lite", 0.2,
                true, "https://api.groq.com/openai/v1", "", "openai/gpt-oss-120b", 0.2);
        assertInstanceOf(GeminiChatModel.class, geminiOnlyChat);
        assertInstanceOf(GeminiEmbeddingModel.class, config.geminiProfileEmbeddingModel(
                "https://generativelanguage.googleapis.com", "gem-key", "gemini-embedding-001", 768, 100, "",
                false, true, ""));
        assertEquals("Gemini (gemini-3.5-flash-lite / gemini-embedding-001)",
                config.geminiProfileAiModeInfo(
                        "gem-key", "gemini-3.5-flash-lite", "gemini-embedding-001",
                        false, true, "", "openai/gpt-oss-120b").mode());

        // 2. Gemini + Groq chat fallback + local embedding fallback (default)
        ChatModel fallbackChat = config.geminiProfileChatModel(
                "https://generativelanguage.googleapis.com", "gem-key", "gemini-3.5-flash-lite", 0.2,
                true, "https://api.groq.com/openai/v1", "gsk-key", "openai/gpt-oss-120b", 0.2);
        assertInstanceOf(FallbackChatModel.class, fallbackChat);
        EmbeddingModel fallbackEmbed = config.geminiProfileEmbeddingModel(
                "https://generativelanguage.googleapis.com", "gem-key", "gemini-embedding-001", 768, 100, "",
                true, true, "gsk-key");
        assertInstanceOf(LocalFallbackEmbeddingModel.class, fallbackEmbed);
        assertEquals("Gemini (gemini-3.5-flash-lite / gemini-embedding-001) + Groq chat fallback (openai/gpt-oss-120b) + local embedding fallback",
                config.geminiProfileAiModeInfo(
                        "gem-key", "gemini-3.5-flash-lite", "gemini-embedding-001",
                        true, true, "gsk-key", "openai/gpt-oss-120b").mode());

        // 3. Groq fallback explicitly disabled
        ChatModel geminiWhenDisabled = config.geminiProfileChatModel(
                "https://generativelanguage.googleapis.com", "gem-key", "gemini-3.5-flash-lite", 0.2,
                false, "https://api.groq.com/openai/v1", "gsk-key", "openai/gpt-oss-120b", 0.2);
        assertInstanceOf(GeminiChatModel.class, geminiWhenDisabled);

        // 4. Groq only when Gemini key is blank (uses local lexical embeddings)
        ChatModel groqOnlyChat = config.geminiProfileChatModel(
                "https://generativelanguage.googleapis.com", "", "gemini-3.5-flash-lite", 0.2,
                true, "https://api.groq.com/openai/v1", "gsk-key", "openai/gpt-oss-120b", 0.2);
        assertInstanceOf(GroqChatModel.class, groqOnlyChat);
        EmbeddingModel localEmbed = config.geminiProfileEmbeddingModel(
                "https://generativelanguage.googleapis.com", "", "gemini-embedding-001", 768, 100, "",
                true, true, "gsk-key");
        assertInstanceOf(DeterministicLocalEmbeddingModel.class, localEmbed);
        assertEquals("Groq (openai/gpt-oss-120b / Local lexical embeddings)",
                config.geminiProfileAiModeInfo(
                        "", "gemini-3.5-flash-lite", "gemini-embedding-001",
                        true, true, "gsk-key", "openai/gpt-oss-120b").mode());

        // 5. Neither key configured -> clear startup error
        assertThrows(IllegalStateException.class, () -> config.geminiProfileChatModel(
                "https://generativelanguage.googleapis.com", "", "gemini-3.5-flash-lite", 0.2,
                true, "https://api.groq.com/openai/v1", "", "openai/gpt-oss-120b", 0.2));
        assertThrows(IllegalStateException.class, () -> config.geminiProfileEmbeddingModel(
                "https://generativelanguage.googleapis.com", "", "gemini-embedding-001", 768, 100, "",
                true, true, ""));

        // 6. Standalone groq profile
        assertInstanceOf(GroqChatModel.class, config.groqProfileChatModel(
                "https://api.groq.com/openai/v1", "gsk-key", "openai/gpt-oss-120b", 0.2));
        assertInstanceOf(DeterministicLocalEmbeddingModel.class, config.groqProfileEmbeddingModel());
        assertEquals("Groq (openai/gpt-oss-120b / Local lexical embeddings)",
                config.groqProfileAiModeInfo("openai/gpt-oss-120b").mode());
    }

    private static class StubEmbeddingModel implements EmbeddingModel {
        private final float[] vector;
        RuntimeException failure;
        int calls = 0;

        StubEmbeddingModel(float[] vector, RuntimeException failure) {
            this.vector = vector;
            this.failure = failure;
        }

        @Override
        public EmbeddingResponse call(EmbeddingRequest request) {
            calls++;
            if (failure != null) {
                throw failure;
            }
            List<Embedding> embeddings = new ArrayList<>();
            for (int i = 0; i < request.getInstructions().size(); i++) {
                embeddings.add(new Embedding(vector.clone(), i));
            }
            return new EmbeddingResponse(embeddings);
        }

        @Override
        public float[] embed(Document document) {
            return embed(document.getText());
        }

        @Override
        public float[] embed(String text) {
            return call(new EmbeddingRequest(List.of(text), null)).getResults().get(0).getOutput();
        }

        @Override
        public int dimensions() {
            return vector.length;
        }
    }

    private static class StubChatModel implements ChatModel {
        private final String provider;
        private final String model;
        private final String reply;
        private final RuntimeException failure;
        int calls = 0;

        StubChatModel(String provider, String model, String reply, RuntimeException failure) {
            this.provider = provider;
            this.model = model;
            this.reply = reply;
            this.failure = failure;
        }

        @Override
        public ChatResponse call(Prompt prompt) {
            calls++;
            if (failure != null) {
                throw failure;
            }
            ChatResponseMetadata metadata = ChatResponseMetadata.builder()
                    .model(model)
                    .keyValue("provider", provider)
                    .build();
            return new ChatResponse(List.of(new Generation(new AssistantMessage(reply))), metadata);
        }
    }
}
