# Cypress tradicional via OpenSpec — o agente escreve o teste, você mantém

> Este doc cobre o primeiro degrau: um change OpenSpec **de testes** e o spec Cypress que o agente escreveu. OpenSpec já foi explicado no [projeto 03](../../03-agentes-de-codigo-com-openspec/docs/02-openspec.md); aqui só o que é novo. Arquivos: [`openspec/changes/create-event-tests/`](../openspec/changes/create-event-tests/proposal.md) e [`frontend-e2e/cypress/e2e/event-registration.cy.ts`](../frontend-e2e/cypress/e2e/event-registration.cy.ts).
>
> **Em 30 segundos**
>
> - **E2E** (ponta a ponta) testa como o usuário: abre o navegador, digita, clica e confere o que aparece.
> - O change `create-event-tests` descreve **o que** testar (sucesso + formulário vazio) e uma **regra de ouro**: Cypress tradicional, sem IA no teste.
> - O agente gera um spec comum: `cy.visit`, `cy.get('#nome').type(...)`, `should('be.visible')`. Determinístico, rápido, grátis.
> - O change ficou **aberto e desatualizado** em relação ao código: bom exemplo do que conferir antes de arquivar.

---

## O que é

**Analogia: o cliente oculto.** A loja contrata alguém para entrar como cliente comum, comprar algo e relatar se deu certo. O teste E2E é esse cliente oculto: ele não sabe nada do código, só usa a tela.

```text
unitário (projeto 03)          E2E (aqui)
──────────────────────         ──────────────────────────────────────────
ValidationPipe.transform()     navegador ─► /event/new ─► digita ─► clica
  └─ prova o DTO                  └─► Angular ─► POST /api/events ─► NestJS
                                         └─► "✓ Evento cadastrado com sucesso!"
```

O IA entra **antes** do teste existir: o agente lê o change e escreve o spec. Depois disso, o teste é código normal, como qualquer outro.

> ✅ **Checkpoint**: no degrau 1, a IA é **autora** do teste. Na execução, não tem IA nenhuma.

---

## O change de testes

```markdown
<!-- openspec/changes/create-event-tests/design.md (trecho) -->
**Goals:**
- Implement a success scenario for event registration.
- Implement an error scenario for empty form submission.
- Adhere to traditional Cypress syntax (`cy.get`, `cy.contains`, `should`).

**Non-Goals:**
- Using AI-based testing libraries.

## Decisions

- **Selector Strategy**: Use `id` and `class` selectors defined in the component template (`#nome`, `#endereco`, `#capacidade`, `#data`, `.submit-btn`).
```

E a tarefa que fecha o `tasks.md`:

```markdown
<!-- openspec/changes/create-event-tests/tasks.md (trecho) -->
## Rule of Gold Compliance
- [ ] 3.3 Verify code uses traditional Cypress commands (`cy.get`, `cy.contains`, `should`).
```

A "regra de ouro" é um **non-goal** transformado em critério de aceite: o agente poderia ser "criativo" e usar `cy.prompt`, mas este change pede um teste que roda igual sempre, sem custo de IA. A versão com IA é outro arquivo, de propósito ([doc 02](./02-cy-prompt.md)).

### Os cenários

```markdown
<!-- openspec/changes/create-event-tests/specs/event-registration-e2e/spec.md (trecho) -->
#### Scenario: Submitting Empty Form
- **WHEN** the user navigates to `/event/new`
- **AND** clicks "Cadastrar Evento" without filling any fields
- **THEN** native validation error messages MUST appear for all required fields.
```

---

## Como está no projeto: o spec

```typescript
// frontend-e2e/cypress/e2e/event-registration.cy.ts
describe('Event Registration', () => {
  beforeEach(() => {
    cy.visit('/event/new');
  });

  it('should successfully register a new event', () => {
    // Fill the form fields
    cy.get('#nome').type('DevConf Brasil');
    cy.get('#endereco').type('Main Street, 456');
    cy.get('#capacidade').type('200');
    cy.get('#data').type('2026-06-15');

    // Click the submit button
    cy.get('.submit-btn').click();

    // Assert that the success message is visible
    cy.get('.success-msg').should('be.visible').and('contain', 'Evento cadastrado com sucesso!');
  });

  it('should show error messages when submitting an empty form', () => {
    // Click the submit button without filling anything
    cy.get('.submit-btn').click();

    // Assert that error messages appear for all required fields
    cy.get('.error-text').should('have.length', 4);
    cy.get('.error-text').eq(0).should('contain', 'O nome é obrigatório.');
```

| Comando | O que faz |
| --- | --- |
| `cy.visit('/event/new')` | Abre a rota; relativa ao `baseUrl` |
| `cy.get(seletor)` | Acha o elemento, **esperando** até aparecer (retry automático) |
| `.type(texto)` / `.click()` | Age como o usuário |
| `.should('be.visible')` | Asserção que também espera, até o timeout |
| `.eq(0)` | O primeiro de vários elementos |

Por que o form vazio dá **4** erros e não 3? Porque `capacidade` começa em `0` e o formulário exige `Validators.min(1)`: "vazio" para o usuário já é inválido para o form. O teste conhece essa regra porque o agente leu o componente.

### Cypress dentro do Nx

```typescript
// frontend-e2e/cypress.config.ts
export default defineConfig({
  // Cypress Cloud: o cy.prompt exige um projeto lá. Defina CYPRESS_PROJECT_ID com o ID do seu projeto.
  projectId: process.env['CYPRESS_PROJECT_ID'],
  e2e: {
    ...nxE2EPreset(__filename, {
      cypressDir: 'cypress',
    }),
    baseUrl: 'http://localhost:4200',
  },
});
```

O plugin `@nx/cypress/plugin` (registrado no [`nx.json`](../nx.json)) lê esse arquivo e cria os targets `e2e`, `open-cypress` e `e2e-ci` para o projeto `frontend-e2e`.

> ✅ **Checkpoint**: change diz o quê; o agente escreve `cy.get`/`should`; o Nx sabe rodar.

---

## ⚠️ Pegadinhas

- **Change aberto e desatualizado.** O change não foi arquivado, as tasks estão todas `[ ]` e o design manda criar o arquivo em `frontend-e2e/src/e2e/`, mas ele está em `frontend-e2e/cypress/e2e/`. Quem lê o change acha que nada foi feito. O `/opsx:apply` marca as tasks; se o código foi feito "por fora", o change apodrece.
- **"Native validation" que não é nativa.** O cenário fala em mensagens de validação **nativas** do navegador. O Angular desliga a validação nativa nos formulários (`novalidate`) e mostra as **suas** mensagens (`.error-text`). O teste acertou; a spec ficou imprecisa.
- **Seletores de estilo.** `#nome`, `.submit-btn`, `.error-text` são `id` e classes de CSS. Se alguém renomear a classe para estilizar, o teste quebra sem a feature ter mudado. A recomendação do próprio Cypress é atributo dedicado: `data-cy="submit"`.
- **Dois plugins disputando o target `e2e`.** O [`nx.json`](../nx.json) registra o plugin do Playwright **e** o do Cypress, ambos com `targetName: "e2e"`, e o `frontend-e2e` tem os dois arquivos de config. Qual roda em `nx e2e frontend-e2e` depende da ordem dos plugins. Dê nomes diferentes (`e2e-cypress`, `e2e-playwright`) ou rode o Cypress direto.
- **Dado que acumula.** Cada execução do teste de sucesso cria um evento na API (em memória). Hoje não atrapalha; com banco, o segundo run pode falhar por duplicidade.

---

## 🧪 Exercício

1. Corrija o change: ajuste o caminho no `design.md`/`proposal.md` para `cypress/e2e/`, troque "native validation" por "mensagens de validação do formulário", marque as tasks e rode `/opsx:archive`. Veja nascer `openspec/specs/event-registration-e2e/spec.md`.
2. Adicione `data-cy` nos inputs e no botão do [`event-registration.component.html`](../frontend/src/app/event-registration/event-registration.component.html) e reescreva os seletores.
3. Renomeie o target do Cypress no `nx.json` para `e2e-cypress` e rode `npx nx e2e-cypress frontend-e2e`.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Proposal | [`create-event-tests/proposal.md`](../openspec/changes/create-event-tests/proposal.md) | Capability `event-registration-e2e` |
| Regra de ouro | [`create-event-tests/design.md`](../openspec/changes/create-event-tests/design.md) | Non-goal "AI-based testing libraries" |
| Tasks abertas | [`create-event-tests/tasks.md`](../openspec/changes/create-event-tests/tasks.md) | Tudo `[ ]`, caminho `src/e2e` |
| Cenários | [`create-event-tests/specs/.../spec.md`](../openspec/changes/create-event-tests/specs/event-registration-e2e/spec.md) | Sucesso e form vazio |
| Spec Cypress | [`event-registration.cy.ts`](../frontend-e2e/cypress/e2e/event-registration.cy.ts) | `cy.get`, `should`, 4 erros |
| Config | [`cypress.config.ts`](../frontend-e2e/cypress.config.ts) | `nxE2EPreset`, `baseUrl` |
| Plugins | [`nx.json`](../nx.json) | Playwright e Cypress com `targetName: "e2e"` |
| Tela testada | [`event-registration.component.html`](../frontend/src/app/event-registration/event-registration.component.html) | `#nome`, `.submit-btn`, `.error-text`, `.success-msg` |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · cy.prompt](./02-cy-prompt.md)**
