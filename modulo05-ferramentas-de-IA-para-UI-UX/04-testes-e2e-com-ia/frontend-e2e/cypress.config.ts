import { nxE2EPreset } from '@nx/cypress/plugins/cypress-preset';
import { defineConfig } from 'cypress';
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
