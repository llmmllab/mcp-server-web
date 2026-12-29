# Web MCP Server - Docker image for Kubernetes deployment
# Build: docker build -t ${REGISTRY:-localhost:31500}/mcp-server-web:${TAG:-latest} .

FROM python:3.12-slim

LABEL maintainer="Scott Long <scott@llmmllab.com>"
LABEL description="Web Search & Fetch MCP Server"
LABEL version="1.0.0"

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# Install system deps: curl, uv, and Playwright browser dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    # Playwright Chromium dependencies
    libnss3 \
    libnspr4 \
    libdbus-1-3 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libxkbcommon0 \
    libatspi2.0-0 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libpango-1.0-0 \
    libcairo2 \
    libasound2 \
    libx11-xcb1 \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    && mv /root/.local/bin/uv /usr/local/bin/uv \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy application code
COPY . .

# Install dependencies
RUN uv pip install --system .

# Install Playwright browsers AS THE mcp USER, into a path both users can read.
#
# Two things were wrong with the previous arrangement, and the second one is
# silent:
#
# 1. `playwright install chromium` ran as root, so the browser landed in
#    /root/.cache/ms-playwright. /root is drwx------, so once we switch to USER
#    mcp below the browser is unreachable and Chromium cannot start:
#      "Executable doesn't exist at /home/mcp/.cache/ms-playwright/..."
#
# 2. tools/fetch.py::_render_with_playwright catches every exception and
#    returns None. So a missing browser does not raise — fetch_page just falls
#    back to the unrendered HTML and the SPA support silently does nothing.
#    That is why this went unnoticed for months.
#
# PLAYWRIGHT_BROWSERS_PATH pins the install to a world-readable location so it
# cannot depend on whichever user's $HOME happens to run the install.
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright

RUN useradd -m -s /bin/bash mcp && \
    chown -R mcp:mcp /app && \
    mkdir -p "$PLAYWRIGHT_BROWSERS_PATH" && \
    chown -R mcp:mcp "$PLAYWRIGHT_BROWSERS_PATH" && \
    su mcp -c "playwright install chromium" && \
    chmod -R a+rX "$PLAYWRIGHT_BROWSERS_PATH"

# Switch to non-root user
USER mcp

# Expose port for streaming HTTP transport
EXPOSE 8000

# Run the baked system install directly. NOT `uv run` — that creates/syncs a
# fresh project .venv at container start (re-downloading playwright etc.),
# ignoring the build-time `uv pip install --system .` above. That runtime sync
# blows past the liveness window and crashloops the pod (exit 137).
CMD ["python", "server.py"]
