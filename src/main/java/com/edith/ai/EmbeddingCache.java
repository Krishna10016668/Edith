package com.edith.ai;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Thread-safe bounded LRU cache for embedding vectors keyed by SHA-256 of
 * (model, dimensions, text). Optionally persists entries to a local binary file
 * so re-indexing or restarting the server does not re-consume API quota.
 */
class EmbeddingCache {

    private static final Logger log = LoggerFactory.getLogger(EmbeddingCache.class);
    private static final int FILE_MAGIC = 0x45444348; // "EDCH"
    private static final int FILE_VERSION = 1;

    private final Path cacheFile;
    private final int maxEntries;
    private final LinkedHashMap<String, float[]> entries;
    private boolean dirty;

    EmbeddingCache(Path cacheFile, int maxEntries) {
        if (maxEntries <= 0) {
            throw new IllegalArgumentException("Embedding cache maxEntries must be positive, got: " + maxEntries);
        }
        this.cacheFile = cacheFile;
        this.maxEntries = maxEntries;
        this.entries = new LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<String, float[]> eldest) {
                return size() > EmbeddingCache.this.maxEntries;
            }
        };
        if (this.cacheFile != null) {
            loadFromDisk();
        }
    }

    static String computeKey(String modelResource, int dimensions, String text) {
        String safeModel = modelResource == null ? "" : modelResource;
        String safeText = text == null ? "" : text;
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            digest.update(safeModel.getBytes(StandardCharsets.UTF_8));
            digest.update((byte) 0);
            digest.update(Integer.toString(dimensions).getBytes(StandardCharsets.UTF_8));
            digest.update((byte) 0);
            digest.update(safeText.getBytes(StandardCharsets.UTF_8));
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 algorithm is unavailable in this JVM.", e);
        }
    }

    synchronized float[] get(String key) {
        float[] vector = entries.get(key);
        return vector == null ? null : vector.clone();
    }

    synchronized void put(String key, float[] vector) {
        if (key == null || vector == null) {
            return;
        }
        entries.put(key, vector.clone());
        dirty = true;
    }

    synchronized int size() {
        return entries.size();
    }

    synchronized void persistIfDirty() {
        if (cacheFile == null || !dirty) {
            return;
        }
        Path parent = cacheFile.toAbsolutePath().getParent();
        Path tempFile = null;
        try {
            if (parent != null) {
                Files.createDirectories(parent);
            }
            tempFile = Files.createTempFile(parent, "gemini-embeddings-", ".tmp");
            try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(tempFile)))) {
                out.writeInt(FILE_MAGIC);
                out.writeInt(FILE_VERSION);
                out.writeInt(entries.size());
                for (Map.Entry<String, float[]> entry : entries.entrySet()) {
                    byte[] keyBytes = entry.getKey().getBytes(StandardCharsets.UTF_8);
                    float[] vector = entry.getValue();
                    out.writeInt(keyBytes.length);
                    out.write(keyBytes);
                    out.writeInt(vector.length);
                    for (float value : vector) {
                        out.writeFloat(value);
                    }
                }
            }
            try {
                Files.move(tempFile, cacheFile, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException ignored) {
                Files.move(tempFile, cacheFile, StandardCopyOption.REPLACE_EXISTING);
            }
            dirty = false;
            log.debug("Persisted {} cached embedding entries to '{}'.", entries.size(), cacheFile);
        } catch (IOException ex) {
            log.warn("Failed to persist embedding cache to '{}': {}", cacheFile, ex.getMessage());
            if (tempFile != null) {
                try {
                    Files.deleteIfExists(tempFile);
                } catch (IOException ignored) {
                    // Best-effort cleanup
                }
            }
        }
    }

    private void loadFromDisk() {
        if (!Files.exists(cacheFile)) {
            return;
        }
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(cacheFile)))) {
            int magic = in.readInt();
            int version = in.readInt();
            if (magic != FILE_MAGIC || version != FILE_VERSION) {
                log.warn("Ignoring embedding cache '{}' due to unsupported header (magic=0x{}, version={}).",
                        cacheFile, Integer.toHexString(magic), version);
                return;
            }
            int count = in.readInt();
            if (count < 0 || count > 1_000_000) {
                log.warn("Ignoring embedding cache '{}' due to invalid entry count: {}", cacheFile, count);
                return;
            }
            int loaded = 0;
            for (int i = 0; i < count; i++) {
                int keyLen = in.readInt();
                if (keyLen <= 0 || keyLen > 1024) {
                    throw new IOException("Invalid key length: " + keyLen);
                }
                byte[] keyBytes = in.readNBytes(keyLen);
                if (keyBytes.length != keyLen) {
                    throw new IOException("Unexpected EOF while reading cache key.");
                }
                int vecLen = in.readInt();
                if (vecLen < 0 || vecLen > 16_384) {
                    throw new IOException("Invalid vector length: " + vecLen);
                }
                float[] vector = new float[vecLen];
                for (int j = 0; j < vecLen; j++) {
                    vector[j] = in.readFloat();
                }
                entries.put(new String(keyBytes, StandardCharsets.UTF_8), vector);
                loaded++;
            }
            log.info("Loaded {} cached embeddings from '{}'.", loaded, cacheFile);
        } catch (IOException ex) {
            entries.clear();
            log.warn("Failed to load embedding cache from '{}'; starting with an empty cache: {}",
                    cacheFile, ex.getMessage());
        }
    }
}
