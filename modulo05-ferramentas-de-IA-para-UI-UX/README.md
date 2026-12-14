# Módulo 05 — Ferramentas de IA para UI/UX

Nos módulos 02 a 04, o LLM estava **dentro** do software: gateways, grafos, agentes. Este módulo vira a câmera e trata a IA como **ferramenta de quem constrói produto digital**, acompanhando um produto da ideia até a produção:

```text
discovery ──► prototipação ──► desenvolvimento ──► qualidade ──► produto com IA
   01              02                03                04              05
```

Cada projeto corresponde a uma unidade do curso, na mesma ordem. A stack muda de Node/LangChain para **front-end**: Angular 21 (standalone + signals), NestJS num monorepo Nx, Cypress, Angular SSR e Genkit, com o ecossistema Google (AI Studio, Gemini, Stitch) nos exemplos. Os fundamentos (prompts estruturados, design system, spec-driven, testes, IA no servidor) valem para qualquer modelo.

## Projetos

| # | Projeto | Fase | Status | Descrição |
|---|---------|------|--------|-----------|
| 01 | [discovery-e-refinamento](./01-discovery-e-refinamento/) | Discovery | ✅ concluído | Prompts versionados (sem app) para estressar o requisito do Pix Agendado, desenhar o fluxo em Mermaid, gerar mensagens de UX writing em JSON e transformar feedback bruto (com PII) em backlog priorizado |
| 02 | [prototipacao-e-design-to-code](./02-prototipacao-e-design-to-code/) | Prototipação | ✅ concluído | Pix App em Angular 21: design tokens gerados de um briefing, extrato a partir de print + specs do Figma, comprovante a partir do Google Stitch, modal acessível e costura com o agente do editor + Angular CLI MCP |
| 03 | [agentes-de-codigo-com-openspec](./03-agentes-de-codigo-com-openspec/) | Desenvolvimento | ✅ concluído | Plataforma de Call for Papers num monorepo Nx (NestJS + Angular + tipos compartilhados), com features implementadas por um agente a partir de changes OpenSpec (propose → apply → archive) |
| 04 | [testes-e2e-com-ia](./04-testes-e2e-com-ia/) | Qualidade | ✅ concluído (change de testes ainda aberto) | Cópia do 03 + testes E2E da tela de evento de três jeitos: Cypress tradicional escrito via OpenSpec, `cy.prompt` em linguagem natural e o agente operando o navegador pelo Playwright MCP |
| 05 | [ia-integrada-ao-app](./05-ia-integrada-ao-app/) | Produto com IA | ✅ concluído | Brag-Bot: Angular SSR cujo `server.ts` expõe `POST /api/brag`, que chama um flow do Genkit (Gemini 2.5 Flash) com schema Zod; front com signals e regras do agente em `GEMINI.md` |

## Requisitos gerais

| Requisito | Versão mínima | Observação |
| --- | --- | --- |
| **Node.js** | 20.19+ / 22.12+ | Exigência do Angular 21 |
| **npm** | 10+ | — |
| **Playground de LLM** | — | Projeto 01 (Google AI Studio ou equivalente); sem código |
| **Chave do Google AI Studio** | — | Projeto 05: `GEMINI_API_KEY` |
| **Conta no Cypress Cloud** | — | Opcional, só para o `cy.prompt` do projeto 04 (`CYPRESS_PROJECT_ID`) |
| **Figma / Google Stitch** | — | Opcional: os artefatos gerados já estão no projeto 02 |
| **Agente de código com MCP** | — | VS Code + Copilot, Gemini CLI ou similar, para reproduzir os fluxos com Angular CLI MCP, OpenSpec e Playwright MCP |

> Cada projeto tem seu próprio `README.md` e `docs/` com instruções de execução.

## Conceitos abordados

- Rubber ducking estruturado: system instructions com papel, tarefa, regras e formato para achar unhappy paths, estados de UI e regras conflitantes
- Prompts versionados no repositório e rastreabilidade (briefing → fluxo, ticket → item de backlog)
- Diagrama como código com Mermaid (`graph TD`, decisões, `classDef`) e os erros de sintaxe que a IA comete
- UX writing com IA: style guide (blameless, resolutivo, glossário) no prompt e saída como dicionário i18n
- Temperature (0 para dados, alta para redação) e safety settings
- Data discovery: sanitização de PII/ruído e destilação em backlog com valores fechados e JSON cru
- Design tokens com nomes semânticos, tema escuro com `prefers-color-scheme`, `color-mix()` e os erros de token inexistente
- Design → código com IA: print + specs do Figma Dev Mode; Google Stitch como protótipo refatorado para componente
- Angular 21 moderno: standalone, signals, `input()`/`output()`, `computed()`, control flow `@if`/`@for`/`@empty`, rotas lazy
- Acessibilidade exigida no prompt: WAI-ARIA, foco, ESC, contraste
- Iteração com o agente do editor (`@arquivo`, prompt de sistema × pedido) e Angular CLI MCP
- Monorepo Nx com contrato compartilhado entre NestJS e Angular; validação com `class-validator` + `ValidationPipe`
- OpenSpec: change (proposal, design, tasks, delta specs), archive, specs vivas e comandos `/opsx:*`
- Testes E2E: Cypress tradicional, `cy.prompt` (cache e self-healing) e Playwright MCP (árvore de acessibilidade com refs)
- IA dentro do produto: flow do Genkit com schema Zod e `.describe()`, chamada no servidor do Angular SSR, Firebase AI Logic como alternativa
- Arquivo de contexto do agente (`GEMINI.md`) e por que lint e revisão continuam necessários

## Documentação de conceitos (projeto 01)

Documentação aprofundada em [`01-discovery-e-refinamento/docs/`](./01-discovery-e-refinamento/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./01-discovery-e-refinamento/docs/00-START-HERE.md) | O módulo, a pergunta da unidade, trilha, mapa dos arquivos e como reproduzir |
| [01-refinamento-de-requisitos-com-ia.md](./01-discovery-e-refinamento/docs/01-refinamento-de-requisitos-com-ia.md) | Rubber ducking estruturado, as 4 peças de um prompt, estados de UI, prompts versionados |
| [02-fluxos-com-mermaid.md](./01-discovery-e-refinamento/docs/02-fluxos-com-mermaid.md) | Diagrama como código, vocabulário Mermaid, `classDef` e o erro de sintaxe da IA |
| [03-ux-writing-com-ia.md](./01-discovery-e-refinamento/docs/03-ux-writing-com-ia.md) | Style guide em prompt e dicionário i18n |
| [04-temperature-e-safety-settings.md](./01-discovery-e-refinamento/docs/04-temperature-e-safety-settings.md) | Temperature e filtros de segurança |
| [05-data-discovery-do-feedback-ao-backlog.md](./01-discovery-e-refinamento/docs/05-data-discovery-do-feedback-ao-backlog.md) | Sanitizer + distiller: PII, enums, JSON cru |
| [06-glossario.md](./01-discovery-e-refinamento/docs/06-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 02)

Documentação aprofundada em [`02-prototipacao-e-design-to-code/docs/`](./02-prototipacao-e-design-to-code/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./02-prototipacao-e-design-to-code/docs/00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-design-tokens-com-ia.md](./02-prototipacao-e-design-to-code/docs/01-design-tokens-com-ia.md) | Briefing → tokens, tema escuro, `color-mix()` e tokens que não existem |
| [02-figma-para-codigo.md](./02-prototipacao-e-design-to-code/docs/02-figma-para-codigo.md) | Print + specs do Dev Mode + prompt; Angular moderno |
| [03-stitch-e-refatoracao.md](./02-prototipacao-e-design-to-code/docs/03-stitch-e-refatoracao.md) | Protótipo do Google Stitch refatorado para componente com tokens |
| [04-componentes-acessiveis-com-ia.md](./02-prototipacao-e-design-to-code/docs/04-componentes-acessiveis-com-ia.md) | Modal acessível, foco, ESC e contraste |
| [05-iterando-com-o-agente-no-editor.md](./02-prototipacao-e-design-to-code/docs/05-iterando-com-o-agente-no-editor.md) | Pedidos com `@arquivo`, Angular CLI MCP e o menu que ficou de exercício |
| [06-glossario.md](./02-prototipacao-e-design-to-code/docs/06-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 03)

Documentação aprofundada em [`03-agentes-de-codigo-com-openspec/docs/`](./03-agentes-de-codigo-com-openspec/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./03-agentes-de-codigo-com-openspec/docs/00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-monorepo-nx-e-contrato-compartilhado.md](./03-agentes-de-codigo-com-openspec/docs/01-monorepo-nx-e-contrato-compartilhado.md) | Nx, apps × libs, `SpeakerDTO` compartilhado, proxy |
| [02-openspec.md](./03-agentes-de-codigo-com-openspec/docs/02-openspec.md) | Change, delta spec, archive, specs vivas, `/opsx:*`; comparação com Spec Kit |
| [03-feature-fullstack-guiada-por-spec.md](./03-agentes-de-codigo-com-openspec/docs/03-feature-fullstack-guiada-por-spec.md) | Cenário → NestJS + `ValidationPipe` → Angular com signals e ARIA → testes |
| [04-glossario.md](./03-agentes-de-codigo-com-openspec/docs/04-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 04)

O projeto 04 nasce como cópia do 03 e não repete a documentação dele.

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./04-testes-e2e-com-ia/docs/00-START-HERE.md) | A escada de autonomia da IA em testes, trilha, mapa do código e como rodar |
| [01-cypress-tradicional-via-openspec.md](./04-testes-e2e-com-ia/docs/01-cypress-tradicional-via-openspec.md) | Change de testes, regra de ouro, Cypress no Nx, seletores e divergências |
| [02-cy-prompt.md](./04-testes-e2e-com-ia/docs/02-cy-prompt.md) | Linguagem natural, cache, self-healing e quando usar |
| [03-playwright-mcp.md](./04-testes-e2e-com-ia/docs/03-playwright-mcp.md) | Árvore de acessibilidade, refs e o agente operando o navegador |
| [04-glossario.md](./04-testes-e2e-com-ia/docs/04-glossario.md) | Termos novos |

## Documentação de conceitos (projeto 05)

Documentação aprofundada em [`05-ia-integrada-ao-app/docs/`](./05-ia-integrada-ao-app/docs/):

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./05-ia-integrada-ao-app/docs/00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-genkit-flows.md](./05-ia-integrada-ao-app/docs/01-genkit-flows.md) | `defineFlow`, schemas com `.describe()`, `ai.generate` estruturado, Developer UI |
| [02-api-de-ia-no-servidor-ssr.md](./05-ia-integrada-ao-app/docs/02-api-de-ia-no-servidor-ssr.md) | Chave no servidor, `server.ts` do SSR, hidratação e Firebase AI Logic |
| [03-front-consumindo-a-ia.md](./05-ia-integrada-ao-app/docs/03-front-consumindo-a-ia.md) | Service com signals, loading, mapeamento e o contrato que vaza |
| [04-regras-do-agente-gemini-md.md](./05-ia-integrada-ao-app/docs/04-regras-do-agente-gemini-md.md) | `GEMINI.md`, Angular CLI MCP e o código que desobedece às regras |
| [05-glossario.md](./05-ia-integrada-ao-app/docs/05-glossario.md) | Termos novos |

## Próximos passos

Todas as unidades do módulo 05 estão na wiki. Os exercícios 🧪 de cada projeto (listados no `00-START-HERE.md` de cada um) são o melhor jeito de revisar. O próximo módulo é o **06 — AIOps e Engenharia Agêntica**: comece pelo [projeto 01](../modulo06-aiops-engenharia-agentica/01-fundamentos-e-iac-copilot/docs/00-START-HERE.md) ou veja o [roteiro do módulo](../modulo06-aiops-engenharia-agentica/README.md).
