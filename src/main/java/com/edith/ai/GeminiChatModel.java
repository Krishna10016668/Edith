package com.edith.ai;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonInclude;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Profile;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.List;

/**
 * Native Google Gemini REST implementation of Spring AI's ChatModel.
 * Active on the 'gemini' profile.
 *
 * Uses the native Gemini generateContent endpoint with the x-goog-api-key header
 * so the API key never appears in request URLs or logs.
 */
@Component
@Profile("gemini")
public class GeminiChatModel implements ChatModel {

    private static final Logger log = LoggerFactory.getLogger(GeminiChatModel.class);

    private final RestClient restClient;
    private final String apiKey;
    private final String model;
    private final double temperature;

    @Autowired
    public GeminiChatModel(
            @Value("${edith.gemini.base-url:https://generativelanguage.googleapis.com}") String baseUrl,
            @Value("${edith.gemini.api-key:}") String apiKey,
            @Value("${edith.gemini.chat.model:gemini-3.5-flash-lite}") String model,
            @Value("${edith.gemini.chat.temperature:0.2}") double temperature) {
        this(RestClient.builder(), baseUrl, apiKey, model, temperature);
    }

    GeminiChatModel(
            RestClient.Builder restClientBuilder,
            String baseUrl,
            String apiKey,
            String model,
            double temperature) {
        if (apiKey == null || apiKey.isBlank()) {
            throw new IllegalStateException(
                    "GEMINI_API_KEY is not set. Set the GEMINI_API_KEY environment variable or run with --spring.profiles.active=offline.");
        }
        this.restClient = restClientBuilder.baseUrl(baseUrl).build();
        this.apiKey = apiKey.trim();
        this.model = model.trim();
        this.temperature = temperature;
        log.info("Initialized GeminiChatModel with model '{}'.", this.model);
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        if (prompt == null || prompt.getInstructions() == null || prompt.getInstructions().isEmpty()) {
            return buildResponse("The provided prompt was empty. Unable to generate an answer.");
        }

        List<Part> systemParts = new ArrayList<>();
        List<Content> contents = new ArrayList<>();

        for (Message message : prompt.getInstructions()) {
            if (message == null || message.getText() == null || message.getText().isBlank()) {
                continue;
            }
            if (message.getMessageType() == MessageType.SYSTEM) {
                systemParts.add(new Part(message.getText()));
            } else {
                String role = message.getMessageType() == MessageType.ASSISTANT ? "model" : "user";
                contents.add(new Content(role, List.of(new Part(message.getText()))));
            }
        }

        if (contents.isEmpty()) {
            return buildResponse("The provided prompt contained no user message.");
        }

        Content systemInstruction = systemParts.isEmpty() ? null : new Content(null, systemParts);
        GenerateContentRequest request = new GenerateContentRequest(
                systemInstruction,
                contents,
                new GenerationConfig(temperature)
        );

        GenerateContentResponse response = restClient.post()
                .uri("/v1beta/models/{model}:generateContent", model)
                .header("x-goog-api-key", apiKey)
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .body(GenerateContentResponse.class);

        String text = extractText(response);
        return buildResponse(text);
    }

    private String extractText(GenerateContentResponse response) {
        if (response == null || response.candidates() == null || response.candidates().isEmpty()) {
            return "The provided document does not contain sufficient information to answer this question.";
        }
        Content content = response.candidates().get(0).content();
        if (content == null || content.parts() == null || content.parts().isEmpty()) {
            return "The provided document does not contain sufficient information to answer this question.";
        }
        StringBuilder sb = new StringBuilder();
        for (Part part : content.parts()) {
            if (part != null && part.text() != null) {
                sb.append(part.text());
            }
        }
        String result = sb.toString().trim();
        return result.isEmpty()
                ? "The provided document does not contain sufficient information to answer this question."
                : result;
    }

    private ChatResponse buildResponse(String text) {
        return new ChatResponse(List.of(new Generation(new AssistantMessage(text))));
    }

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record GenerateContentRequest(
            Content systemInstruction,
            List<Content> contents,
            GenerationConfig generationConfig
    ) {}

    @JsonInclude(JsonInclude.Include.NON_NULL)
    record Content(String role, List<Part> parts) {}

    record Part(String text) {}

    record GenerationConfig(double temperature) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    record GenerateContentResponse(List<Candidate> candidates) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    record Candidate(Content content) {}
}
