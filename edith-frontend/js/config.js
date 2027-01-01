/**
 * Edith Frontend Configuration
 *
 * Concepts for Beginners:
 * - Centralized Configuration: By keeping API_BASE_URL in this single file,
 *   you only need to change it here if your Spring Boot backend runs on a different
 *   port or host.
 */
const isLocalHost =
    window.location.protocol === 'file:' ||
    window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1';

const APP_CONFIG = {
    // Use local Spring Boot backend during local development; Render backend when deployed
    API_BASE_URL: isLocalHost ? 'http://localhost:8080' : 'https://edith-xk46.onrender.com'
};
