# Por onde começar

Segundo projeto do módulo 05. O [projeto 01](../../01-discovery-e-refinamento/docs/00-START-HERE.md) refinou o requisito do Pix Agendado sem escrever código. Agora a gente constrói as telas, e a IA entra em cada passo do caminho **design → código**.

---

## O que estamos construindo e por quê

A pergunta desta unidade:

> **"Como sair do design para o código com IA sem que cada tela vire um design system diferente?"**

Quem já pediu "faz essa tela" para um LLM conhece o resultado: funciona, mas cada componente tem suas próprias cores hex, seus `padding: 13px`, sua fonte. Três telas depois, o app parece uma colcha de retalhos. A resposta da unidade é: **primeiro os tokens, depois as telas**, e todo prompt proíbe valor solto.

| Etapa | Entrada | Saída | Doc |
| --- | --- | --- | --- |
| Tokens | [`branding-briefing.txt`](../briefing/branding-briefing.txt) | [`src/styles.css`](../src/styles.css) | [01](./01-design-tokens-com-ia.md) |
| Extrato | print do Figma + [`figma-specs.txt`](../briefing/figma-specs.txt) | [`pix-history`](../src/app/pix-history/pix-history.component.ts) | [02](./02-figma-para-codigo.md) |
| Comprovante | prompt no Stitch → [`comprovante_stitch.html`](../stitch/comprovante_stitch.html) | [`pix-receipt`](../src/app/pix-receipt/pix-receipt.ts) | [03](./03-stitch-e-refatoracao.md) |
| Modal de erro | prompt de a11y | [`error-modal`](../src/app/components/error-modal/error-modal.ts) | [04](./04-componentes-acessiveis-com-ia.md) |
| Costura | pedidos pequenos ao agente | rotas, menu, fluxo transferência → comprovante | [05](./05-iterando-com-o-agente-no-editor.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | Trilha do [projeto 01](../../01-discovery-e-refinamento/docs/00-START-HERE.md#trilha-de-leitura) | As 4 peças de prompt e o tom das mensagens |
| 1 | [01-design-tokens-com-ia.md](./01-design-tokens-com-ia.md) | A base: sem tokens, o resto não se sustenta |
| 2 | [02-figma-para-codigo.md](./02-figma-para-codigo.md) | O caminho "design pronto" → componente, e o Angular moderno que aparece em tudo |
| 3 | [03-stitch-e-refatoracao.md](./03-stitch-e-refatoracao.md) | O caminho "IA desenha" → código bruto → componente do nosso padrão |
| 4 | [04-componentes-acessiveis-com-ia.md](./04-componentes-acessiveis-com-ia.md) | Acessibilidade como requisito do prompt, não como retrabalho |
| 5 | [05-iterando-com-o-agente-no-editor.md](./05-iterando-com-o-agente-no-editor.md) | Como costurar tudo com pedidos curtos e o Angular CLI MCP |
| 6 | [06-glossario.md](./06-glossario.md) | Consulta rápida |

---

## Mapa do código

Tudo é novo (primeiro projeto com código do módulo). Em ordem de leitura:

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`briefing/branding-briefing.txt`](../briefing/branding-briefing.txt) | 01 | Marca em texto: cores, fontes, espaçamentos |
| [`prompts/design-tokens-generator.md`](../prompts/design-tokens-generator.md) | 01 | Prompt de sistema: briefing → CSS Custom Properties |
| [`src/styles.css`](../src/styles.css) | 01 | Os tokens, com tema escuro via `prefers-color-scheme` |
| [`briefing/figma-specs.txt`](../briefing/figma-specs.txt), [`imagem/extrato-pix.png`](../imagem/extrato-pix.png) | 02 | Layout e medidas do Dev Mode + print |
| [`prompts/figma-to-angular.md`](../prompts/figma-to-angular.md), [`prompts/componente-figma.txt`](../prompts/componente-figma.txt) | 02 | Prompt de sistema + pedido ao agente |
| [`src/app/pix-history/`](../src/app/pix-history/pix-history.component.ts) | 02 | Extrato: interface `Transaction`, signal, `@for` |
| [`briefing/google-stitch.txt`](../briefing/google-stitch.txt), [`stitch/comprovante_stitch.html`](../stitch/comprovante_stitch.html) | 03 | Prompt do Stitch + HTML/Tailwind exportado |
| [`prompts/stitch-code-refactor.md`](../prompts/stitch-code-refactor.md), [`prompts/refatoracao-stich.txt`](../prompts/refatoracao-stich.txt) | 03 | Prompt de refatoração + pedido |
| [`src/app/pix-receipt/`](../src/app/pix-receipt/pix-receipt.ts) | 03 | Comprovante: `input.required()`, `CurrencyPipe` |
| [`prompts/a11y-component-generator.md`](../prompts/a11y-component-generator.md) | 04 | Prompt de componente acessível |
| [`src/app/components/error-modal/`](../src/app/components/error-modal/error-modal.ts) | 04 | Modal: `role="alertdialog"`, ESC, foco |
| [`src/app/pix-transfer/`](../src/app/pix-transfer/pix-transfer.ts) | 05 | Formulário, regra de R$ 5.000, troca para o comprovante |
| [`src/app/app.routes.ts`](../src/app/app.routes.ts), [`src/app/app.html`](../src/app/app.html) | 05 | Rotas lazy e menu lateral |
| [`prompts/adicionar-fluxo-comprovante.txt`](../prompts/adicionar-fluxo-comprovante.txt), [`criacao-menu-extrato.txt`](../prompts/criacao-menu-extrato.txt), [`correcao_css.md`](../prompts/correcao_css.md) | 05 | Os pedidos incrementais ao agente |
| [`.vscode/mcp.json`](../.vscode/mcp.json) | 05 | Angular CLI MCP |

---

## O fluxo em uma linha

```text
briefing ─► [LLM] ─► styles.css (tokens)
                         ▲  consumido por todos
Figma (print + specs) ─► [agente] ─► PixHistory
Stitch (prompt) ─► HTML+Tailwind ─► [agente: refatore p/ tokens] ─► PixReceipt
/pix: PixTransfer ─(valor ≤ 5000)─► PixReceipt     (valor > 5000)─► ErrorModal
```

---

## Como rodar e ver o que importa

```bash
npm install
npm start      # http://localhost:4200
npm test
```

1. Em `/pix`, digite um valor **acima de 5000** e confirme: abre o modal. Aperte **ESC**: ele fecha (doc 04).
2. Digite **5000 ou menos**: o formulário some e aparece o comprovante (doc 03 e 05).
3. Vá em `/extrato` e reduza a janela para menos de 600px: os itens viram coluna (doc 02).
4. Mude o SO para tema escuro: as cores trocam sem recarregar (doc 01).

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Corrigir os três tokens/cores inválidos no CSS | [01 · Design tokens](./01-design-tokens-com-ia.md#-exercício) |
| Corrigir o contraste do menu lateral | [04 · Acessibilidade](./04-componentes-acessiveis-com-ia.md#-exercício) |
| Implementar o menu hambúrguer com `isMenuOpen` | [05 · Iterando](./05-iterando-com-o-agente-no-editor.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Design tokens com IA](./01-design-tokens-com-ia.md)**
