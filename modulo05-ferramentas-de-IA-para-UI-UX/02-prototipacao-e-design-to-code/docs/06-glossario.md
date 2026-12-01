# Glossário — 02-prototipacao-e-design-to-code

Termos já cobertos no [glossário do projeto 01](../../01-discovery-e-refinamento/docs/06-glossario.md) (system instructions, estados de UI, UX writing) não são repetidos aqui. MCP está no [glossário do módulo 03, projeto 05](../../../modulo03-mcp-na-pratica/05-mcps-do-zero/docs/04-glossario.md).

---

## Design system

| Termo | Definição |
| --- | --- |
| **Design system** | Conjunto de regras, tokens e componentes que dá consistência visual a um produto. |
| **Design token** | Decisão de design com nome (`--color-primary`), consumida pelo código no lugar do valor cru. |
| **Nome semântico** | Nome que diz a função (`--color-action`), não a aparência (`--green`). |
| **CSS Custom Property** | Variável nativa do CSS (`--nome: valor`), lida com `var(--nome)` em tempo de execução. |
| **`:root`** | Seletor do elemento raiz; onde os tokens globais são declarados. |
| **`prefers-color-scheme`** | Media query que detecta tema claro/escuro do sistema operacional. |
| **`color-mix()`** | Função CSS que mistura duas cores numa proporção; usada para derivar variações de um token. |
| **Escala de espaçamento** | Conjunto fechado de espaços (8/16/24/32px), em vez de valores livres. |
| **Briefing de marca** | Descrição textual da identidade visual (cores, fontes, espaçamentos). |

---

## Design → código

| Termo | Definição |
| --- | --- |
| **Handoff** | Passagem do design para o desenvolvimento. |
| **Figma Dev Mode** | Painel do Figma que mostra medidas, layout e estilos de cada camada para devs. |
| **Auto Layout** | Layout automático do Figma; equivale a flexbox. |
| **Google Stitch** | Ferramenta do Google que gera telas (visual + HTML/Tailwind) a partir de um prompt. |
| **Tailwind CSS** | Framework de CSS com classes utilitárias (`text-5xl`, `bg-accent`). |
| **Protótipo × produção** | Código para validar a ideia × código que segue os padrões do projeto. |
| **Material Symbols** | Fonte de ícones do Google, usada por nome (`check_circle`). |

---

## Angular 21

| Termo | Definição |
| --- | --- |
| **Standalone component** | Componente que declara as próprias dependências em `imports`, sem `NgModule`. |
| **Signal** | Valor reativo: lê com `x()`, escreve com `x.set()`/`x.update()`. |
| **`input()` / `input.required()`** | Entrada do componente como signal; `required` obriga o pai a passar o valor. |
| **`output()`** | Evento emitido pelo componente para o pai (`(close)="..."`). |
| **Control flow (`@if`, `@for`, `@else`)** | Sintaxe nativa de condicional e loop no template. |
| **`track`** | Identidade de cada item no `@for` (como a `key` do React). |
| **Pipe** | Transformação de exibição no template (`currency`, `date`). |
| **`loadComponent`** | Rota que carrega o componente sob demanda (lazy loading). |
| **`routerLink`** | Diretiva de link interno entre rotas. |
| **`@HostListener`** | Decorator que escuta eventos no elemento host ou no `document`. |
| **Angular CLI MCP** | Servidor MCP do Angular CLI (`npx @angular/cli mcp`) que dá ao agente acesso à doc e boas práticas. |

---

## Acessibilidade

| Termo | Definição |
| --- | --- |
| **A11y** | Abreviação de *accessibility* (a + 11 letras + y). |
| **WCAG** | Diretrizes de acessibilidade para conteúdo web; AA é o nível usual. |
| **WAI-ARIA** | Atributos (`role`, `aria-*`) que descrevem a interface para tecnologias assistivas. |
| **`role="alertdialog"`** | Diálogo que comunica algo urgente e exige resposta. |
| **`aria-modal`** | Indica que o conteúdo fora do diálogo está inativo. |
| **`aria-labelledby` / `aria-describedby`** | Apontam para os elementos que dão nome e descrição ao componente. |
| **`aria-hidden`** | Esconde um elemento decorativo do leitor de tela. |
| **Focus trap** | Manter o foco do Tab dentro do modal enquanto ele está aberto. |
| **Razão de contraste** | Diferença de luminosidade entre texto e fundo; AA exige 4,5:1 para texto normal. |

---

## Trabalho com o agente

| Termo | Definição |
| --- | --- |
| **Prompt de sistema × pedido** | Regras reutilizáveis (`.md`) × tarefa pontual (`.txt`). |
| **`@arquivo`** | Referência a um arquivo no chat do agente do editor, que o coloca no contexto. |

---

⬅️ Anterior: [05 · Iterando com o agente no editor](./05-iterando-com-o-agente-no-editor.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 03, [Por onde começar](../../03-agentes-de-codigo-com-openspec/docs/00-START-HERE.md)**
