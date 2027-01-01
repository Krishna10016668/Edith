package com.edith.ai;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Profile;

/**
 * Configures ChatModel, EmbeddingModel, and AiModeInfo beans for the 'gemini' and 'groq' profiles.
 *
 * In the 'gemini' profile:
 * - When only GEMINI_API_KEY is set: uses Gemini directly (existing behavior).
 * - When both GEMINI_API_KEY and GROQ_API_KEY are set (and edith.groq.enabled=true):
 *   wraps Gemini chat with automatic Groq fallback (embeddings remain on Gemini because
 *   GroqCloud does not provide a native embeddings endpoint).
 * - When GEMINI_API_KEY is set and edith.gemini.embedding.local-fallback-enabled=true (default):
 *   wraps GeminiEmbeddingModel with DeterministicLocalEmbeddingModel fallback so PDF indexing
 *   still succeeds if Gemini's daily embedding quota is exhausted.
 * - When GEMINI_API_KEY is blank and GROQ_API_KEY is set: starts with Groq chat paired with
 *   DeterministicLocalEmbeddingModel so the server can still run.
 */
@Configuration
public class AiProviderConfig {

    private static final Logger log = LoggerFactory.getLogger(AiProviderConfig.class);

    @Bean
    @Profile("gemini")
    public ChatModel geminiProfileChatModel(
            @Value("${edith.gemini.base-url:https://generativelanguage.googleapis.com}") String geminiBaseUrl,
            @Value("${edith.gemini.api-key:}") String geminiApiKey,
            @Value("${edith.gemini.chat.model:gemini-3.5-flash-lite}") String geminiChatModel,
            @Value("${edith.gemini.chat.temperature:0.2}") double geminiTemperature,
            @Value("${edith.groq.enabled:true}") boolean groqEnabled,
            @Value("${edith.groq.base-url:https://api.groq.com/openai/v1}") String groqBaseUrl,
            @Value("${edith.groq.api-key:}") String groqApiKey,
            @Value("${edith.groq.chat.model:openai/gpt-oss-120b}") String groqChatModel,
            @Value("${edith.groq.chat.temperature:0.2}") double groqTemperature) {

        boolean hasGemini = hasText(geminiApiKey);
        boolean hasGroq = groqEnabled && hasText(groqApiKey);

        if (hasGemini && hasGroq) {
            ChatModel primary = new GeminiChatModel(geminiBaseUrl, geminiApiKey, geminiChatModel, geminiTemperature);
            ChatModel fallback = new GroqChatModel(groqBaseUrl, groqApiKey, groqChatModel, groqTemperature);
            return new FallbackChatModel(primary, "gemini", fallback, "groq");
        }
        if (hasGemini) {
            return new GeminiChatModel(geminiBaseUrl, geminiApiKey, geminiChatModel, geminiTemperature);
        }
        if (hasGroq) {
            return new GroqChatModel(groqBaseUrl, groqApiKey, groqChatModel, groqTemperature);
        }
        throw new IllegalStateException(
                "GEMINI_API_KEY is not set. Set GEMINI_API_KEY (and optionally GROQ_API_KEY for chat fallback), "
                        + "or run with --spring.profiles.active=offline.");
    }

    @Bean
    @Profile("gemini")
    public EmbeddingModel geminiProfileEmbeddingModel(
            @Value("${edith.gemini.base-url:https://generativelanguage.googleapis.com}") String geminiBaseUrl,
            @Value("${edith.gemini.api-key:}") String geminiApiKey,
            @Value("${edith.gemini.embedding.model:gemini-embedding-001}") String geminiEmbeddingModel,
            @Value("${edith.gemini.embedding.dimensions:768}") int geminiDimensions,
            @Value("${edith.gemini.embedding.cache-max-entries:5000}") int geminiCacheMaxEntries,
            @Value("${edith.gemini.embedding.cache-file:}") String geminiCacheFile,
            @Value("${edith.gemini.embedding.local-fallback-enabled:true}") boolean localEmbeddingFallbackEnabled,
            @Value("${edith.groq.enabled:true}") boolean groqEnabled,
            @Value("${edith.groq.api-key:}") String groqApiKey) {

        if (hasText(geminiApiKey)) {
            EmbeddingModel geminiEmbeddings = new GeminiEmbeddingModel(
                    geminiBaseUrl, geminiApiKey, geminiEmbeddingModel, geminiDimensions,
                    geminiCacheMaxEntries, geminiCacheFile);
            if (localEmbeddingFallbackEnabled) {
                return new LocalFallbackEmbeddingModel(geminiEmbeddings, new DeterministicLocalEmbeddingModel());
            }
            return geminiEmbeddings;
        }
        if (groqEnabled && hasText(groqApiKey)) {
            log.warn("GEMINI_API_KEY is not set; using DeterministicLocalEmbeddingModel with Groq chat "
                    + "(GroqCloud does not provide a native embeddings API).");
            return new DeterministicLocalEmbeddingModel();
        }
        throw new IllegalStateException(
                "GEMINI_API_KEY is not set. Set GEMINI_API_KEY (or GROQ_API_KEY to run Groq chat with local embeddings), "
                        + "or run with --spring.profiles.active=offline.");
    }

    @Bean
    @Profile("gemini")
    public AiModeInfo geminiProfileAiModeInfo(
            @Value("${edith.gemini.api-key:}") String geminiApiKey,
            @Value("${edith.gemini.chat.model:gemini-3.5-flash-lite}") String geminiChatModel,
            @Value("${edith.gemini.embedding.model:gemini-embedding-001}") String geminiEmbeddingModel,
            @Value("${edith.gemini.embedding.local-fallback-enabled:true}") boolean localEmbeddingFallbackEnabled,
            @Value("${edith.groq.enabled:true}") boolean groqEnabled,
            @Value("${edith.groq.api-key:}") String groqApiKey,
            @Value("${edith.groq.chat.model:openai/gpt-oss-120b}") String groqChatModel) {

        boolean hasGemini = hasText(geminiApiKey);
        boolean hasGroq = groqEnabled && hasText(groqApiKey);

        if (hasGemini) {
            StringBuilder mode = new StringBuilder(String.format(
                    "Gemini (%s / %s)", geminiChatModel, geminiEmbeddingModel));
            if (hasGroq) {
                mode.append(String.format(" + Groq chat fallback (%s)", groqChatModel));
            }
            if (localEmbeddingFallbackEnabled) {
                mode.append(" + local embedding fallback");
            }
            return new AiModeInfo(mode.toString());
        }
        return new AiModeInfo(String.format("Groq (%s / Local lexical embeddings)", groqChatModel));
    }

    @Bean
    @Profile("groq")
    public ChatModel groqProfileChatModel(
            @Value("${edith.groq.base-url:https://api.groq.com/openai/v1}") String groqBaseUrl,
            @Value("${edith.groq.api-key:}") String groqApiKey,
            @Value("${edith.groq.chat.model:openai/gpt-oss-120b}") String groqChatModel,
            @Value("${edith.groq.chat.temperature:0.2}") double groqTemperature) {
        return new GroqChatModel(groqBaseUrl, groqApiKey, groqChatModel, groqTemperature);
    }

    @Bean
    @Profile("groq")
    public EmbeddingModel groqProfileEmbeddingModel() {
        log.info("Using DeterministicLocalEmbeddingModel for the 'groq' profile "
                + "(GroqCloud does not provide a native embeddings API).");
        return new DeterministicLocalEmbeddingModel();
    }

    @Bean
    @Profile("groq")
    public AiModeInfo groqProfileAiModeInfo(
            @Value("${edith.groq.chat.model:openai/gpt-oss-120b}") String groqChatModel) {
        return new AiModeInfo(String.format("Groq (%s / Local lexical embeddings)", groqChatModel));
    }

    private static boolean hasText(String value) {
        return value != null && !value.isBlank();
    }
}
