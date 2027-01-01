package com.edith.exception;

/**
 * Thrown when embedding the search query fails on the provider that indexed the active document,
 * and switching to the local lexical fallback would mix incompatible vector spaces.
 */
public class EmbeddingProviderMismatchException extends RuntimeException {

    public EmbeddingProviderMismatchException(String message, Throwable cause) {
        super(message, cause);
    }
}
