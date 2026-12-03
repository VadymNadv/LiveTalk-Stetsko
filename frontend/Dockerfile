# ─────────────────────────────────────────────────────────────────────────────
# Сторінка «Жива історія» (Next.js 14).
# NEXT_PUBLIC_* вшиваються під час збірки — після зміни треба перезібрати образ.
#   NEXT_PUBLIC_PERSONA_ID   яка постать (stetsko / shevchenko)
#   NEXT_PUBLIC_BACKEND_URL  same-origin = той самий адрес, що й сторінка (через Caddy)
# ─────────────────────────────────────────────────────────────────────────────
FROM node:20-bookworm-slim AS build
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG NEXT_PUBLIC_PERSONA_ID=stetsko
ARG NEXT_PUBLIC_BACKEND_URL=same-origin
ENV NEXT_PUBLIC_PERSONA_ID=$NEXT_PUBLIC_PERSONA_ID \
    NEXT_PUBLIC_BACKEND_URL=$NEXT_PUBLIC_BACKEND_URL
RUN npm run build && npm prune --omit=dev

FROM node:20-bookworm-slim
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 PORT=3000 HOSTNAME=0.0.0.0
COPY --from=build /app/package.json ./
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/.next ./.next
COPY --from=build /app/next.config.js ./
EXPOSE 3000
CMD ["npx", "next", "start", "-p", "3000", "-H", "0.0.0.0"]
