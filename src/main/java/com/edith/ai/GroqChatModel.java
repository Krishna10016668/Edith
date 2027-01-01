package com.edith.ai;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonInclude;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.metadata.ChatResponseMetadata;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.List;

/**
 * OpenAI-compatible REST implementation of Spring AI's ChatModel for GroqCloud.
 *
 * Uses POST {baseUrl}/chat/completions (default base URL: https://api.groq.com/openai/v1)
 * with the Authorization Bearer header so the API key never appears in request URLs or logs.
 * Also works with any OpenAI-compatible provider if edith.groq.base-url is overridden.
 */
public class GroqChatModel implements ChatModel {

    private static final Logger log = LoggerFactory.getLogger(GroqChatModel.class);
    private static final String DEFAULT_BASE_URL = "https://api.groq.com/openai/v1";
    private static final String INSUFFICIENT_INFO_TEXT =
            "The provided document does not contain sufficient information to answer this question.";

    private final RestClient restClient;
    private final String chatCompletionsPath;
    private final String apiKey;
    private final String model;
    private final double temperature;

    public GroqChatModel(String baseUrl, String apiKey, String model, double temperature) {
        this(RestClient.builder(), baseUrl, apiKey, model, temperature);
    }

    GroqChatModel(
            RestClient.Builder restClientBuilder,
            String baseUrl,
            String apiKey,
            String model,
            double temperature) {
        if (apiKey == null || apiKey.isBlank()) {
            throw new IllegalStateException(
                    "GROQ_API_KEY is not set. Set the GROQ_API_KEY environment variable or disable Groq fallback.");
        }
        String normalizedBaseUrl = normalizeBaseUrl(baseUrl);
        this.chatCompletionsPath = normalizedBaseUrl.endsWith("/v1")
                ? "/chat/completions"
                : "/v1/chat/completions";
        this.restClient = restClientBuilder.baseUrl(normalizedBaseUrl).build();
        this.apiKey = apiKey.trim();
        this.model = model.trim();
        this.temperature = temperature;
        log.info("Initialized GroqChatModel with model '{}' (endpoint '{}').",
                this.model, normalizedBaseUrl + this.chatCompletionsPath);
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        if (prompt == null || prompt.getInstructions() == null || prompt.getInstructions().isEmpty()) {
            return buildResponse("The provided prompt was empty. Unable to generate an answer.");
        }

        List<ChatMessage> messages = new ArrayList<>();
        boolean hasNonSystemMessage = false;

        for (Message message : prompt.getInstructions()) {
            if (message == null || message.getText() == null || message.getText().isBlank()) {
                continue;
            }
            String role = switch (message.getMessageType()) {
                case SYSTEM -> "system";
                case ASSISTANT -> "assistant";
                default -> "user";
            };
            if (message.getMessageType() != MessageType.SYSTEM) {
                hasNonSystemMessage = true;
            }
            messages.add(new ChatMessage(role, message.getText()));
        }

        if (!hasNonSystemMessage) {
            return buildResponse("The provided prompt contained no user message.");
        }

        ChatCompletionRequest request = new ChatCompletionRequest(model, messages, temperature);

        ChatCompletionResponse response = restClient.post()
                .uri(chatCompletionsPath)
                .header(HttpHeaders.AUTHORIZATION, "Bearer " + apiKey)
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .body(ChatCompletionResponse.class);

        String text = extractText(response);
        return buildResponse(text);
    }

    private String extractText(ChatCompletionResponse response) {
        if (response == null || response.choices() == null || response.choices().isEmpty()) {
            return INSUFFICIENT_INFO_TEXT;
        }
        ChoiceMessage message = response.choices().get(0).message();
        if (message == null || message.content() == null) {
            return INSUFFICIENT_INFO_TEXT;
        }
        String result = message.content().trim();
        return result.isEmpty() ? INSUFFICIENT_INFO_TEXT : result;
    }

    private ChatResponse buildResponse(String text) {
        ChatResponseMetadata metadata = ChatResponseMetadata.builder()
                .model(model)
                .keyValue("provider", "groq")
                .keyValue("fallbackUsed", false)
                .build();
        return new ChatResponse(List.of(new Generation(new AssistantMessage(text))), metadata);
    }

    static String normalizeBaseUrl(String baseUrl) {
        String trimmed = (baseUrl == null || baseUrl.isBlank()) ? DEFAULT_BASE_URL : baseUrl.trim();
        while (trimmed.endsWith("/")) {
            trimmed = trimmed.substring(0, trimmed.length() - 1);
        }
        return trimmed;
    }

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record ChatCompletionRequest(
            String model,
            List<ChatMessage> messages,
            double temperature
    ) {}

    record ChatMessage(String role, String content) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    record ChatCompletionResponse(List<Choice> choices) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    record Choice(ChoiceMessage message) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    record ChoiceMessage(String content) {}
}
