import { defineRailway, github, project, service } from "railway/iac";
// This repository manages only its own resources in the environment. Other
// repositories export their own partial name.
// See https://docs.railway.com/infrastructure-as-code#multi-repo-projects
export const partial = "skyalert-api";
export default defineRailway(() => {
  const skyalertApi = service("skyalert-api", {
    // Redeploy on every push to main. Needs the Railway GitHub app approved for the aisutd org.
    source: github("aisutd/skyalert", { branch: "main" }),
    build: { buildEnvironment: "V3", builder: "DOCKERFILE", dockerfilePath: "docker/backend.Dockerfile" },
    healthcheck: "/api/health",
    healthcheckTimeout: 120,
    replicas: { "iad": 1 },
  });

  return project("skyalert", {
    variables: { managed: false },
    resources: [skyalertApi],
  });
});
