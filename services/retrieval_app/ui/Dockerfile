# Dev image: Vite dev server có HMR. Bản nginx serve dist/ để khi nào cần deploy mới thêm.
FROM node:22-alpine

WORKDIR /app
RUN corepack enable && corepack prepare pnpm@11.8.0 --activate

COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY . .

EXPOSE 5173
CMD ["pnpm", "dev", "--port", "5173", "--host", "0.0.0.0"]
