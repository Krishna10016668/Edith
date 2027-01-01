package com.edith.controller;

import com.edith.dto.ErrorResponse;
import com.edith.exception.EmbeddingProviderMismatchException;
import com.edith.exception.EmptyPdfException;
import com.edith.exception.InvalidFileException;
import com.edith.exception.NoDocumentIndexedException;
import com.edith.exception.NoDocumentUploadedException;
import com.edith.exception.PdfProcessingException;
import jakarta.servlet.http.HttpServletRequest;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.MissingServletRequestParameterException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.support.MissingServletRequestPartException;
import org.springframework.web.servlet.resource.NoResourceFoundException;

import java.time.Instant;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Centralized exception interceptor for all REST controllers.
 *
 * Concepts for Beginners:
 * - @RestControllerAdvice: Intercepts exceptions thrown by any @RestController across the application.
 *   Acts as an AOP (Aspect-Oriented Programming) advice, preventing try-catch clutter inside controllers.
 * - Uniform Response Structure: Regardless of what fails (validation, corrupted PDF, file size limit),
 *   the client always receives an ErrorResponse DTO with the same consistent schema and appropriate HTTP status.
 * - Security: Internal stack traces are logged on the server for debugging, but never leaked in the HTTP response.
 */
@RestControllerAdvice
public class GlobalExceptionHandler {

    private static final Logger log = LoggerFactory.getLogger(GlobalExceptionHandler.class);
    private static final Pattern RETRY_DELAY_PATTERN =
            Pattern.compile("\"retryDelay\"\\s*:\\s*\"(\\d+(?:\\.\\d+)?)s\"|Please retry in\\s+(\\d+(?:\\.\\d+)?)s");
    private static final Pattern DAILY_QUOTA_PATTERN =
            Pattern.compile("PerDay|requests\\s+per\\s+day", Pattern.CASE_INSENSITIVE);

    /**
     * Handles requests for document chunks or queries when no document has been uploaded yet.
     * HTTP 404 Not Found
     */
    @ExceptionHandler(NoDocumentUploadedException.class)
    public ResponseEntity<ErrorResponse> handleNoDocumentUploaded(
            NoDocumentUploadedException ex, HttpServletRequest request) {

        log.warn("No active document on {}: {}", request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.NOT_FOUND, ex.getMessage(), request);
    }

    /**
     * Handles requests for vector search when no document has been indexed yet.
     * HTTP 404 Not Found
     */
    @ExceptionHandler(NoDocumentIndexedException.class)
    public ResponseEntity<ErrorResponse> handleNoDocumentIndexed(
            NoDocumentIndexedException ex, HttpServletRequest request) {

        log.warn("No indexed document on {}: {}", request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.NOT_FOUND, ex.getMessage(), request);
    }

    /**
     * Handles invalid client input (missing files, bad file extensions, magic byte mismatch).
     * HTTP 400 Bad Request
     */
    @ExceptionHandler(InvalidFileException.class)
    public ResponseEntity<ErrorResponse> handleInvalidFile(
            InvalidFileException ex, HttpServletRequest request) {

        log.warn("Invalid file request on {}: {}", request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.BAD_REQUEST, ex.getMessage(), request);
    }

    /**
     * Handles illegal arguments (e.g. invalid chunking configuration).
     * HTTP 400 Bad Request
     */
    @ExceptionHandler(IllegalArgumentException.class)
    public ResponseEntity<ErrorResponse> handleIllegalArgument(
            IllegalArgumentException ex, HttpServletRequest request) {

        log.warn("Illegal argument on {}: {}", request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.BAD_REQUEST, ex.getMessage(), request);
    }

    /**
     * Handles payload validation failures triggered by @Valid.
     * HTTP 400 Bad Request
     */
    @ExceptionHandler(org.springframework.web.bind.MethodArgumentNotValidException.class)
    public ResponseEntity<ErrorResponse> handleValidationException(
            org.springframework.web.bind.MethodArgumentNotValidException ex, HttpServletRequest request) {

        String errorMessage = ex.getBindingResult().getFieldErrors().stream()
                .map(error -> error.getDefaultMessage())
                .findFirst()
                .orElse("Validation failed for request payload.");

        log.warn("Payload validation failed on {}: {}", request.getRequestURI(), errorMessage);
        return buildErrorResponse(HttpStatus.BAD_REQUEST, errorMessage, request);
    }

    /**
     * Handles PDFs that are syntactically valid but contain zero extractable text (e.g. scanned image-only PDFs).
     * HTTP 422 Unprocessable Entity
     */
    @ExceptionHandler(EmptyPdfException.class)
    public ResponseEntity<ErrorResponse> handleEmptyPdf(
            EmptyPdfException ex, HttpServletRequest request) {

        log.warn("Unprocessable empty PDF on {}: {}", request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.UNPROCESSABLE_ENTITY, ex.getMessage(), request);
    }

    /**
     * Handles PDFBox parsing errors, decryption issues, or corrupted PDF streams.
     * HTTP 422 Unprocessable Entity
     */
    @ExceptionHandler(PdfProcessingException.class)
    public ResponseEntity<ErrorResponse> handlePdfProcessing(
            PdfProcessingException ex, HttpServletRequest request) {

        log.error("PDF processing error on {}: {}", request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.UNPROCESSABLE_ENTITY, ex.getMessage(), request);
    }

    /**
     * Handles requests exceeding Spring's configured multipart upload limits.
     * HTTP 413 Payload Too Large
     */
    @ExceptionHandler(MaxUploadSizeExceededException.class)
    public ResponseEntity<ErrorResponse> handleMaxUploadSize(
            MaxUploadSizeExceededException ex, HttpServletRequest request) {

        log.warn("Upload size limit exceeded on {}: {}", request.getRequestURI(), ex.getMessage());
        String message = "File size exceeds the configured maximum allowed upload limit (20MB).";
        return buildErrorResponse(HttpStatus.PAYLOAD_TOO_LARGE, message, request);
    }

    /**
     * Handles missing 'file' multipart parameter in upload requests.
     * HTTP 400 Bad Request
     */
    @ExceptionHandler({MissingServletRequestPartException.class, MissingServletRequestParameterException.class})
    public ResponseEntity<ErrorResponse> handleMissingRequestPart(
            Exception ex, HttpServletRequest request) {

        String paramName = "file";
        if (ex instanceof MissingServletRequestPartException partEx) {
            paramName = partEx.getRequestPartName();
        } else if (ex instanceof MissingServletRequestParameterException paramEx) {
            paramName = paramEx.getParameterName();
        }

        log.warn("Missing required request parameter '{}' on {}: {}", paramName, request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.BAD_REQUEST, "Required request parameter '" + paramName + "' is missing.", request);
    }

    /**
     * Handles requests to unmapped paths (e.g. GET / or /favicon.ico) cleanly.
     * HTTP 404 Not Found
     */
    @ExceptionHandler(NoResourceFoundException.class)
    public ResponseEntity<ErrorResponse> handleNoResourceFound(
            NoResourceFoundException ex, HttpServletRequest request) {

        log.warn("Resource not found on {}: {}", request.getRequestURI(), ex.getMessage());
        String message = "Endpoint not found. Edith's API lives under /api (try GET /api/health) and the web UI is in edith-frontend/index.html.";
        return buildErrorResponse(HttpStatus.NOT_FOUND, message, request);
    }

    /**
     * Handles query embedding failures when switching to local embeddings would mix incompatible vector spaces.
     * HTTP 503 Service Unavailable
     */
    @ExceptionHandler(EmbeddingProviderMismatchException.class)
    public ResponseEntity<ErrorResponse> handleEmbeddingProviderMismatch(
            EmbeddingProviderMismatchException ex, HttpServletRequest request) {

        log.warn("Embedding provider mismatch on {}: {}", request.getRequestURI(), ex.getMessage());
        return buildErrorResponse(HttpStatus.SERVICE_UNAVAILABLE, ex.getMessage(), request);
    }

    /**
     * Handles upstream AI provider rate limit / quota exhaustion errors.
     * HTTP 429 Too Many Requests
     */
    @ExceptionHandler(HttpClientErrorException.TooManyRequests.class)
    public ResponseEntity<ErrorResponse> handleRateLimit(
            HttpClientErrorException.TooManyRequests ex, HttpServletRequest request) {

        String message = buildRateLimitMessage(ex.getResponseBodyAsString());
        log.warn("Upstream rate limit (429) on {}: {}", request.getRequestURI(), message);
        return buildErrorResponse(HttpStatus.TOO_MANY_REQUESTS, message, request);
    }

    /**
     * Fallback handler for any uncaught unexpected exceptions.
     * HTTP 500 Internal Server Error
     */
    @ExceptionHandler(Exception.class)
    public ResponseEntity<ErrorResponse> handleGenericException(
            Exception ex, HttpServletRequest request) {

        log.error("Unhandled exception on {}: {}", request.getRequestURI(), ex.getMessage(), ex);
        String safeMessage = "An unexpected server error occurred while processing your request.";
        return buildErrorResponse(HttpStatus.INTERNAL_SERVER_ERROR, safeMessage, request);
    }

    private String buildRateLimitMessage(String responseBody) {
        String body = responseBody == null ? "" : responseBody;
        boolean dailyQuota = DAILY_QUOTA_PATTERN.matcher(body).find();
        String retryHint = formatRetryDelayHint(body);

        if (dailyQuota) {
            if (retryHint != null) {
                return "AI API daily quota exceeded. Please try again in ~" + retryHint
                        + ", configure Groq chat fallback (GROQ_API_KEY), or switch to the offline profile.";
            }
            return "AI API daily quota exceeded. Please wait for the daily quota reset, configure Groq chat fallback (GROQ_API_KEY), or switch to the offline profile.";
        }
        if (retryHint != null) {
            return "AI API rate limit exceeded. Please retry in ~" + retryHint + ".";
        }
        return "AI API rate limit exceeded. Please wait a moment and try again.";
    }

    private String formatRetryDelayHint(String body) {
        Matcher matcher = RETRY_DELAY_PATTERN.matcher(body);
        if (!matcher.find()) {
            return null;
        }
        String secondsStr = matcher.group(1) != null ? matcher.group(1) : matcher.group(2);
        try {
            long totalSeconds = (long) Math.ceil(Double.parseDouble(secondsStr));
            if (totalSeconds >= 3600) {
                long hours = totalSeconds / 3600;
                long minutes = (totalSeconds % 3600) / 60;
                return minutes > 0 ? hours + "h " + minutes + "m" : hours + "h";
            }
            if (totalSeconds >= 60) {
                long minutes = totalSeconds / 60;
                long seconds = totalSeconds % 60;
                return seconds > 0 ? minutes + "m " + seconds + "s" : minutes + "m";
            }
            return Math.max(1, totalSeconds) + "s";
        } catch (NumberFormatException ignored) {
            return null;
        }
    }

    private ResponseEntity<ErrorResponse> buildErrorResponse(
            HttpStatus status, String message, HttpServletRequest request) {

        ErrorResponse errorResponse = new ErrorResponse(
                Instant.now(),
                status.value(),
                status.getReasonPhrase(),
                message,
                request.getRequestURI()
        );
        return ResponseEntity.status(status).body(errorResponse);
    }
}
