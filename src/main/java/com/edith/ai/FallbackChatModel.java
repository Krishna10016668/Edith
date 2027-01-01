package com.edith.ai;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.metadata.ChatResponseMetadata;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.web.client.RestClientException;

import java.util.Objects;

/**
 * ChatModel wrapper that calls a primary provider (e.g. Gemini) and automatically
 * falls back to a secondary provider (e.g. Groq) when the primary call fails.
 *
 * Metadata on the returned ChatResponse records:
 * - "provider": which provider produced the answer ("gemini" or "groq")
 * - "fallbackUsed": true when the fallback provider answered
 */
public class FallbackChatModel implements ChatModel {

    private static final Logger log = LoggerFactory.getLogger(FallbackChatModel.class);

    private final ChatModel primary;
    private final String primaryProvider;
    private final ChatModel fallback;
    private final String fallbackProvider;

    public FallbackChatModel(
            ChatModel primary,
            String primaryProvider,
            ChatModel fallback,
            String fallbackProvider) {
        this.primary = Objects.requireNonNull(primary, "primary ChatModel must not be null");
        this.primaryProvider = Objects.requireNonNull(primaryProvider, "primaryProvider must not be null");
        this.fallback = Objects.requireNonNull(fallback, "fallback ChatModel must not be null");
        this.fallbackProvider = Objects.requireNonNull(fallbackProvider, "fallbackProvider must not be null");
        log.info("Initialized FallbackChatModel (primary='{}', fallback='{}').",
                this.primaryProvider, this.fallbackProvider);
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        try {
            ChatResponse response = primary.call(prompt);
            return withProviderMetadata(response, primaryProvider, false);
        } catch (RestClientException | IllegalStateException primaryEx) {
            log.warn("Primary chat provider '{}' failed ({}); falling back to '{}'.",
                    primaryProvider, safeErrorSummary(primaryEx), fallbackProvider);
            try {
                ChatResponse fallbackResponse = fallback.call(prompt);
                return withProviderMetadata(fallbackResponse, fallbackProvider, true);
            } catch (RuntimeException fallbackEx) {
                if (fallbackEx != primaryEx) {
                    fallbackEx.addSuppressed(primaryEx);
                }
                log.error("Fallback chat provider '{}' also failed ({}).",
                        fallbackProvider, safeErrorSummary(fallbackEx));
                throw fallbackEx;
            }
        }
    }

    private ChatResponse withProviderMetadata(ChatResponse response, String provider, boolean fallbackUsed) {
        if (response == null) {
            return null;
        }
        ChatResponseMetadata.Builder metadataBuilder = ChatResponseMetadata.builder();
        ChatResponseMetadata existing = response.getMetadata();
        if (existing != null) {
            if (existing.getModel() != null) {
                metadataBuilder.model(existing.getModel());
            }
            if (existing.getId() != null) {
                metadataBuilder.id(existing.getId());
            }
            if (existing.getUsage() != null) {
                metadataBuilder.usage(existing.getUsage());
            }
            if (existing.getRateLimit() != null) {
                metadataBuilder.rateLimit(existing.getRateLimit());
            }
            if (existing.getPromptMetadata() != null) {
                metadataBuilder.promptMetadata(existing.getPromptMetadata());
            }
        }
        metadataBuilder.keyValue("provider", provider);
        metadataBuilder.keyValue("fallbackUsed", fallbackUsed);
        return new ChatResponse(response.getResults(), metadataBuilder.build());
    }

    static String safeErrorSummary(Throwable ex) {
        String message = ex.getMessage();
        if (message == null || message.isBlank()) {
            return ex.getClass().getSimpleName();
        }
        String singleLine = message.replaceAll("\\s+", " ").trim();
        return ex.getClass().getSimpleName() + ": "
                + (singleLine.length() > 200 ? singleLine.substring(0, 200) + "..." : singleLine);
    }
}
