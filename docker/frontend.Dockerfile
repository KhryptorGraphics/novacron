# NovaCron frontend image (Next.js standalone server).
#
# Built by release.yml as novacron-frontend and run by docker-compose.yml
# behind nginx. NEXT_PUBLIC_API_URL is baked into the browser bundle at build
# time; leave it empty (the compose default) so lib/api/origin.ts uses the
# origin the page was loaded from and every API and WebSocket call goes
# through the same reverse proxy.

# Node 26 LTS, the major CI tests on (NODE_VERSION in .github/workflows): its
# bundled npm 11 is the version package-lock.json is maintained with (npm 10
# in Node 22 rejects the lock's `overrides`).
FROM node:26.15.1-alpine AS deps

WORKDIR /app

ARG NEXT_PUBLIC_API_URL=""
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL} \
    NEXT_TELEMETRY_DISABLED=1

COPY frontend/package.json frontend/package-lock.json ./

# No lifecycle scripts: sharp, unrs-resolver and the Next.js compiler come as
# prebuilt optional packages; puppeteer's browser download and msw's worker
# copy are not used by the build.
RUN --mount=type=cache,target=/root/.npm \
    npm ci --ignore-scripts

# docker-compose.dev.yml stops at `deps` (full dependency tree) and runs
# `next dev` on the bind-mounted source.
FROM deps AS builder

# Sign-up's terms links, inlined by the build (empty: no acceptance asked).
ARG NEXT_PUBLIC_TERMS_URL=""
ARG NEXT_PUBLIC_PRIVACY_URL=""
ENV NEXT_PUBLIC_TERMS_URL=${NEXT_PUBLIC_TERMS_URL} \
    NEXT_PUBLIC_PRIVACY_URL=${NEXT_PUBLIC_PRIVACY_URL}

COPY frontend/ ./

RUN npm run build

FROM node:26.15.1-alpine AS runner

WORKDIR /app

ENV NODE_ENV=production \
    PORT=3000 \
    HOSTNAME=0.0.0.0 \
    NEXT_TELEMETRY_DISABLED=1

# `output: 'standalone'` (frontend/next.config.js) traces the server's own
# dependencies into .next/standalone, so the image carries neither the full
# node_modules tree nor the build toolchain. Static assets and public/ are not
# part of the trace and are copied next to it.
COPY --from=builder --chown=node:node /app/.next/standalone ./
COPY --from=builder --chown=node:node /app/.next/static ./.next/static
COPY --from=builder --chown=node:node /app/public ./public

# The node user (uid 1000) from the base image; only .next/cache needs to be
# writable (a tmpfs in docker-compose.yml).
USER node

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD wget -q -O /dev/null http://127.0.0.1:3000/ || exit 1

CMD ["node", "server.js"]
