# Deploying to AWS (ECS Fargate)

> **Status, stated plainly:** the application, tests, load test and drift simulation in this repo were run
> locally. The `Dockerfile`, `docker-compose.yml`, Terraform and CI workflow were **written to be
> deployable but were not executed against Docker or a real AWS account** (the environment they were
> authored in had neither). Treat the checklist at the bottom as the acceptance test for a first deploy.

## What gets created (`infra/terraform`)

| Resource | Purpose |
|---|---|
| ECR repository (immutable tags, scan-on-push) | image registry; a tag always maps to one image so rollbacks are exact |
| ECS cluster + Fargate service (min 2 tasks) | runs the container across two AZs; rolling deploy with circuit-breaker auto-rollback |
| Application Load Balancer + target group | health-checks `/readyz` (200 only once the model is loaded); 30 s connection draining |
| Target-tracking autoscaling | scales 2 -> 8 tasks on ALB requests per target |
| CloudWatch log group (30-day retention) | receives the JSON access and prediction logs from stdout |
| Log metric filter + alarm | turns the app's `"data drift detected"` log line into a `DriftWarnings` metric and an alarm |
| Alarms | p95 target response time > 250 ms, > 5 target 5xx per minute (3 minutes) |
| SNS topic | alarm fan-out (optional e-mail subscription) |
| IAM | execution role (pull image / write logs) and a task role with **no** permissions |
| Security groups | the tasks accept traffic only from the load balancer |

## Deploy

```bash
# 0. prerequisites: AWS credentials, Terraform >= 1.5, Docker, an existing VPC with 2+ public subnets
cd infra/terraform
terraform init
terraform apply -var vpc_id=vpc-xxxx \
  -var 'public_subnet_ids=["subnet-a","subnet-b"]' \
  -var 'task_subnet_ids=["subnet-c","subnet-d"]' \
  -var image_tag=bootstrap        # creates ECR + the rest; tasks stay unhealthy until an image exists

# 1. build and push an image (CI does this with the git SHA as the tag)
REPO=$(terraform output -raw ecr_repository_url)
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}"
docker build -t "$REPO:$(git rev-parse --short HEAD)" ../..
docker push "$REPO:$(git rev-parse --short HEAD)"

# 2. roll out
terraform apply -var image_tag=$(git rev-parse --short HEAD) ...same vars...

# 3. smoke test
curl http://$(terraform output -raw alb_dns_name)/readyz
```

The GitHub Actions workflow `.github/workflows/deploy.yml` automates steps 1-2
using GitHub OIDC (no long-lived AWS keys). It is manual (`workflow_dispatch`) and needs
`AWS_DEPLOY_ROLE_ARN` set as a repository variable.

## First-deploy acceptance checklist

- [ ] `docker build` succeeds and `docker run -p 8000:8000 <image>` serves `/readyz` (the image runs as non-root with a read-only filesystem in compose)
- [ ] `terraform validate` and `terraform plan` are clean
- [ ] ECS tasks reach `RUNNING`, targets go `healthy` in the target group
- [ ] `scripts/load_test.py --url http://<alb>` shows latencies comparable to local numbers plus network RTT
- [ ] `scripts/simulate_drift.py --url http://<alb>` flips `/v1/drift` to `drift`; the `DriftWarnings` metric appears in CloudWatch
- [ ] Kill a task (`aws ecs stop-task`): the service stays available and replaces it
- [ ] Deploy a deliberately broken image: the circuit breaker rolls back

## Things deliberately left for production hardening

* HTTPS: add an ACM certificate and a 443 listener (commented in `main.tf`); redirect 80 -> 443.
* Authentication on `/v1/predict` (API Gateway, ALB OIDC, or an app-level API key), and keep `/metrics`,
  `/v1/drift` internal.
* Remote Terraform state (S3 + DynamoDB lock) and separate environments.
* A model registry / artifact store. Today the model is baked into the image, which makes every release
  immutable and reproducible but couples model updates to image builds (see ARCHITECTURE.md).
