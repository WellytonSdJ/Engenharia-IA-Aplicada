# 05 — IA integrada ao app (Brag-Bot)

App Angular 21 com **SSR** que transforma um rascunho informal ("otimizei a API ontem e ficou 10x mais rápida...") num **brag document** estruturado: título, contexto, ação, impacto, métricas e tecnologias. A chamada ao Gemini mora no **servidor**, num **flow do Genkit** com schema Zod; o front só chama `POST /api/brag`.

```text
Dashboard (Angular) ─► BragService ─► POST /api/brag ─► server.ts (Express, SSR)
                                                          └─► bragGeneratorFlow (Genkit) ─► Gemini 2.5 Flash
```

## Como rodar

Crie uma chave no Google AI Studio e exporte-a (o plugin do Genkit lê `GEMINI_API_KEY` ou `GOOGLE_API_KEY`):

```bash
npm install
export GEMINI_API_KEY="sua-chave"        # PowerShell: $env:GEMINI_API_KEY="sua-chave"
npm start                                # http://localhost:4200 (dev server com SSR e a rota /api/brag)
npm run genkit:ui                        # opcional: Genkit Developer UI para testar o flow sozinho
```

## Estrutura

```text
05-ia-integrada-ao-app/
├── .gemini/GEMINI.md          # regras para o agente de código (Gemini CLI)
├── .vscode/mcp.json           # Angular CLI MCP
└── src/
    ├── flows.ts               # Genkit: schemas Zod + bragGeneratorFlow
    ├── server.ts              # Express do SSR + POST /api/brag
    ├── main.server.ts         # bootstrap no servidor
    └── app/
        ├── services/brag.service.ts   # signals: brags, loading
        ├── dashboard/                 # formulário + lista
        └── detail/                    # detalhe de um brag
```

Documentação de estudo em [`docs/`](./docs/README.md).
