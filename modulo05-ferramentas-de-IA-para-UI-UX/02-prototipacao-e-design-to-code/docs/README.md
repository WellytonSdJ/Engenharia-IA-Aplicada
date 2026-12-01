# Documentação — 02-prototipacao-e-design-to-code

O projeto 01 terminou com o requisito do Pix refinado e as mensagens prontas. Este projeto constrói as **telas**: um app Angular 21 em que quase todo componente foi gerado por IA a partir de um briefing de marca, de um print do Figma e de uma tela do Google Stitch. O fio condutor é o **design system**: a IA gera, mas tudo tem de consumir os mesmos tokens.

> **Estado atual:** 3 rotas/telas (`/pix`, comprovante, `/extrato`) + modal de erro. `npm test` roda os testes-padrão de criação de componente (Vitest). Há divergências entre os prompts e o código, registradas como ⚠️ e 🧪 nos docs.

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código, como rodar e exercícios |
| [01-design-tokens-com-ia.md](./01-design-tokens-com-ia.md) | Briefing → tokens: nomes semânticos, `:root`, escala de 4px, tema escuro, `color-mix()` e os tokens que não existem |
| [02-figma-para-codigo.md](./02-figma-para-codigo.md) | Print + specs do Dev Mode + prompt: o extrato em Angular moderno (standalone, signals, `@for`) |
| [03-stitch-e-refatoracao.md](./03-stitch-e-refatoracao.md) | Tela gerada pelo Google Stitch (HTML + Tailwind) refatorada para componente com tokens |
| [04-componentes-acessiveis-com-ia.md](./04-componentes-acessiveis-com-ia.md) | WAI-ARIA, ESC, foco e contraste: o modal de erro e o que o prompt de a11y exige |
| [05-iterando-com-o-agente-no-editor.md](./05-iterando-com-o-agente-no-editor.md) | Prompts pequenos com `@arquivo`, "siga a doc oficial", Angular CLI MCP e o menu que ficou de exercício |
| [06-glossario.md](./06-glossario.md) | Termos novos do projeto |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [01 / 01-refinamento-de-requisitos-com-ia.md](../../01-discovery-e-refinamento/docs/01-refinamento-de-requisitos-com-ia.md) | As 4 peças de um prompt (papel, tarefa, regras, formato), usadas em todos os prompts daqui |
| [01 / 03-ux-writing-com-ia.md](../../01-discovery-e-refinamento/docs/03-ux-writing-com-ia.md) | Tom das mensagens de erro (o modal de limite usa esse estilo) |
| [modulo03 / 05-mcps-do-zero](../../../modulo03-mcp-na-pratica/05-mcps-do-zero/docs/01-construindo-mcp-server-do-zero.md) | O que é um servidor MCP; aqui só usamos um pronto (Angular CLI MCP) |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Angular 21 | **Nova** na wiki. Standalone components, signals, `input()`/`output()`, control flow `@if`/`@for`, rotas com `loadComponent` |
| CSS Custom Properties | **Nova.** Os design tokens (`--color-primary`, `--spacing-medium`...) |
| Figma (Dev Mode) | **Nova.** Fonte das medidas e do layout do extrato |
| Google Stitch | **Nova.** Gera tela (HTML + Tailwind) a partir de um prompt |
| Material Symbols | **Nova.** Fonte de ícones (`check_circle`, `arrow_downward`...) |
| Angular CLI MCP | **Nova.** Servidor MCP que dá ao agente do editor acesso à doc e às boas práticas do Angular |
| Vitest | **Novo** aqui. Runner de testes padrão do Angular 21 |

---

⬅️ Anterior: [01 · Glossário](../../01-discovery-e-refinamento/docs/06-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
