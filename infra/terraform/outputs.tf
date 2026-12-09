output "ecr_repository_url" {
  value = aws_ecr_repository.this.repository_url
}

output "alb_dns_name" {
  value       = aws_lb.this.dns_name
  description = "curl http://<this>/readyz"
}

output "log_group" {
  value = aws_cloudwatch_log_group.this.name
}
