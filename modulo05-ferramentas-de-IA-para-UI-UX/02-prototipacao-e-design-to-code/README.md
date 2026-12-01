# 02 — Prototipação e design → código (Pix App)

App Angular 21 com três telas do Pix (transferência, comprovante e extrato), construído quase todo **por IA**, a partir de três tipos de entrada de design:

| Entrada | Ferramenta | Virou |
| --- | --- | --- |
| Briefing de marca (texto) | LLM + prompt de tokens | `src/styles.css` (design tokens) |
| Print do Figma + specs do Dev Mode | Agente no editor + prompt figma-to-angular | `PixHistoryComponent` (extrato) |
| Prompt de tela | Google Stitch → HTML+Tailwind → refatoração | `PixReceiptComponent` (comprovante) |

A regra que amarra tudo: **nenhum componente usa cor ou espaçamento solto; tudo consome os tokens**.

## Como rodar

```bash
npm install
npm start          # http://localhost:4200  (rotas /pix e /extrato)
npm test           # Vitest
```

## Estrutura

```text
02-prototipacao-e-design-to-code/
├── briefing/            # entradas de design: marca, specs do Figma, prompt do Stitch
├── imagem/              # print do Figma usado como referência visual
├── stitch/              # HTML bruto exportado do Google Stitch
├── prompts/             # prompts de sistema (.md) e pedidos ao agente (.txt)
├── .vscode/mcp.json     # Angular CLI MCP para o agente do editor
└── src/
    ├── styles.css                     # design tokens
    └── app/
        ├── pix-transfer/              # formulário + regra de limite
        ├── pix-receipt/               # comprovante (veio do Stitch)
        ├── pix-history/               # extrato (veio do Figma)
        └── components/error-modal/    # modal acessível
```

Documentação de estudo em [`docs/`](./docs/README.md).
