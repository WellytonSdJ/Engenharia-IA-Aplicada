# `cy.prompt` — teste em linguagem natural, com cache e autocura

> Este doc cobre o segundo degrau: o mesmo cadastro de evento escrito em frases, com o comando `cy.prompt` do Cypress. Antes, leia [01 · Cypress tradicional](./01-cypress-tradicional-via-openspec.md). Arquivo: [`frontend-e2e/cypress/e2e/event-registration-ai.cy.ts`](../frontend-e2e/cypress/e2e/event-registration-ai.cy.ts).
>
> **Em 30 segundos**
>
> - `cy.prompt([...frases])` manda cada passo para um modelo de IA, que olha o DOM e **gera** os comandos Cypress (`cy.get(...).type(...)`).
> - O código gerado fica em **cache** (compartilhado via Cypress Cloud): da segunda vez, não chama a IA.
> - Se um seletor quebra, ele **se cura** (*self-healing*): gera de novo só aquele passo.
> - Troca: menos manutenção de seletor, mais dependência de nuvem e menos previsibilidade. Exige conta no **Cypress Cloud**.

---

## O que é

```typescript
// frontend-e2e/cypress/e2e/event-registration-ai.cy.ts
describe('Cadastro de Eventos - AI Driven Testing', () => {
  it('Deve executar o fluxo de cadastro e validar o sucesso de forma semântica', () => {
    cy.visit('/event/new');

    // Múltiplos passos em uma única chamada de array para otimizar o LLM
    cy.prompt([
      'Type "Auditório Oracle" in the event name field',
      'Type "Av. Dr. Chucri Zaidan, SP" in the address field',
      'Type "500" in the capacity field',
      'Type "2026-12-31" in the date field',
      'Click the button that submits or saves the event'
    ]);

    // Asserção baseada na intenção visual
    cy.prompt(['Verify that a success message is visible']);
  });
});
```

Repare: não tem `#nome`, não tem `.submit-btn`. "The event name field" é uma **intenção**. Quem decide qual elemento é esse é o modelo, olhando a página.

**Analogia: o GPS × a lista de curvas.** O teste tradicional é a lista de curvas anotada ("segunda à direita, terceira à esquerda"): se a prefeitura muda uma rua, você se perde. O `cy.prompt` é o GPS: você diz o destino ("o campo do nome"), ele calcula a rota, guarda, e recalcula se uma rua fechar.

> ✅ **Checkpoint**: no degrau 2, o teste guarda **a intenção**; o código é gerado (e regenerado) pela IA.

---

## Como funciona por dentro

```text
1ª execução
  frase ─► modelo de IA + DOM atual ─► comandos Cypress gerados ─► executa ─► CACHE (Cypress Cloud)

execuções seguintes
  frase ─► cache hit ─► executa             (sem IA: rápido e sem custo extra)

um seletor quebrou (alguém renomeou o campo)
  frase ─► cache falha ─► IA gera de novo só esse passo ─► executa ─► marca "self-healed" no log
```

| Etapa | O que acontece |
| --- | --- |
| Interpretar | Cada string vira uma intenção: ação + alvo |
| Escolher seletor | O modelo inspeciona o DOM e prefere identificadores estáveis |
| Gerar e rodar | O Command Log mostra a frase **e** os comandos gerados; o botão **Code** exibe o código |
| Cachear | O código gerado é reaproveitado entre máquinas e no CI |
| Autocurar | Se o código em cache falhar, regenera o passo e sinaliza |

Dois detalhes do nosso arquivo:

- **Vários passos num array só.** O comentário explica: "para otimizar o LLM". Uma chamada com 5 passos dá ao modelo o contexto do fluxo inteiro, em vez de 5 chamadas isoladas.
- **Asserção por intenção.** "Verify that a success message is visible" não diz qual texto nem qual classe. Ótimo para resiliência, ruim para precisão: qualquer mensagem verde passaria.

---

## Tradicional × `cy.prompt`

| | `event-registration.cy.ts` | `event-registration-ai.cy.ts` |
| --- | --- | --- |
| Quem escolhe o seletor | O agente, uma vez, no código | A IA, a cada cache miss |
| Mudou a classe do botão | Teste quebra | Autocura |
| Precisa de rede/nuvem | Não | Sim (Cypress Cloud) |
| Custo por execução | Zero | Zero com cache; chamada de IA no miss |
| Asserção | Exata (`contain 'Evento cadastrado com sucesso!'`) | Por intenção ("a success message") |
| Revisão em PR | Lê o código | Lê as frases; o código fica no Cloud (ou é exportado) |
| Bom para | Fluxos críticos e estáveis | Telas que mudam muito, protótipos, quem não programa |

> ✅ **Checkpoint**: `cy.prompt` troca **manutenção de seletor** por **dependência de IA e de nuvem**. Escolha por fluxo, não por moda.

---

## ⚠️ Pegadinhas

- **Sem Cypress Cloud, não roda.** O comando exige conta e um `projectId`. Aqui ele vem de `CYPRESS_PROJECT_ID` (ver [`cypress.config.ts`](../frontend-e2e/cypress.config.ts)). Em CI, isso também é uma credencial a gerenciar.
- **Asserção vaga passa demais.** "A success message is visible" não pega uma mensagem de sucesso **errada**. Para o que importa, seja específico: `'Verify the text "Evento cadastrado com sucesso!" is visible'`.
- **Autocura que esconde mudança.** Se o botão "Cadastrar Evento" virou "Excluir Evento" e o teste se curou clicando nele... o teste passou e a tela está errada. Leia as marcações de self-healing no log; elas são sinal para revisar, não para ignorar.
- **Autocura em toda execução.** Elementos com seletor dinâmico (ids gerados) fazem o passo se curar sempre: mais chamadas de IA, mais lento, cache inútil. Dê um `data-cy` estável a esses elementos.

---

## 🧪 Exercício

1. Rode o teste com IA, abra o botão **Code** no Command Log e copie o código gerado. Compare os seletores com os do [`event-registration.cy.ts`](../frontend-e2e/cypress/e2e/event-registration.cy.ts): a IA escolheu `#nome` ou outra coisa?
2. Renomeie a classe `.submit-btn` no componente e rode os dois specs. Qual quebrou? O outro marcou self-healing?
3. Reescreva a asserção final com o texto exato da mensagem.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| `cy.prompt` | [`event-registration-ai.cy.ts`](../frontend-e2e/cypress/e2e/event-registration-ai.cy.ts) | Array de passos, asserção por intenção |
| Equivalente tradicional | [`event-registration.cy.ts`](../frontend-e2e/cypress/e2e/event-registration.cy.ts) | Mesmo fluxo com seletores fixos |
| Cypress Cloud | [`cypress.config.ts`](../frontend-e2e/cypress.config.ts) | `projectId` via `CYPRESS_PROJECT_ID` |
| Versão do Cypress | [`package.json`](../package.json) | `cypress` 15.x |

---

⬅️ Anterior: [01 · Cypress tradicional via OpenSpec](./01-cypress-tradicional-via-openspec.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · Playwright MCP](./03-playwright-mcp.md)**
