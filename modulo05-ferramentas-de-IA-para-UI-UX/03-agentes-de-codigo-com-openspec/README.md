# 03 — Agentes de código com OpenSpec (CFP Platform)

Plataforma de **Call for Papers** (chamada de palestras para um evento) num monorepo **Nx**: API NestJS, front Angular 21 e uma biblioteca de tipos compartilhados. As features foram implementadas por um **agente de código** a partir de *changes* do **OpenSpec** (proposta → design → specs → tarefas → aplicar → arquivar).

| App/lib | Pasta | O que faz |
| --- | --- | --- |
| API | `api/` | NestJS: `POST/GET /api/speakers` e `POST/GET /api/events`, validação com `class-validator`, armazenamento em memória |
| Front | `frontend/` | Angular 21: envio de palestra, dashboard de palestras e cadastro de local do evento |
| Tipos | `shared-types/` | `SpeakerDTO` e `EventDTO`, importados pelos dois lados via `@cfp-platform/shared-types` |
| E2E | `api-e2e/`, `frontend-e2e/` | Esqueletos de teste E2E (Jest e Playwright) |
| Specs | `openspec/` | Changes arquivados e as specs vivas |
| Agente | `.agent/` | Skills e workflows `/opsx:*` que ensinam o agente a usar o OpenSpec |

## Como rodar

```bash
npm install
npx nx serve frontend     # sobe a API junto (dependsOn api:serve); abra http://localhost:4200
npx nx test api           # Jest: validação do DTO (400)
npx nx test frontend      # testes do componente de envio
```

Documentação de estudo em [`docs/`](./docs/README.md).
