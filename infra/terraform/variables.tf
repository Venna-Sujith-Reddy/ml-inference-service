variable "region" {
  type    = string
  default = "us-east-1"
}

variable "service_name" {
  type    = string
  default = "house-value-inference"
}

variable "vpc_id" {
  type        = string
  description = "Existing VPC to deploy into"
}

variable "public_subnet_ids" {
  type        = list(string)
  description = "Subnets for the load balancer (at least two AZs)"
}

variable "task_subnet_ids" {
  type        = list(string)
  description = "Subnets for the Fargate tasks (private subnets with NAT, or public with assign_public_ip)"
}

variable "assign_public_ip" {
  type    = bool
  default = false
}

variable "allowed_cidrs" {
  type        = list(string)
  default     = ["0.0.0.0/0"]
  description = "Who may reach the load balancer. Restrict this for anything non-public."
}

variable "image_tag" {
  type        = string
  description = "Immutable image tag in ECR (the git SHA in CI)"
}

variable "cpu" {
  type    = number
  default = 512
}

variable "memory" {
  type    = number
  default = 1024
}

variable "workers_per_task" {
  type    = number
  default = 1
}

variable "min_tasks" {
  type    = number
  default = 2 # two AZs: survives a task or AZ failure
}

variable "max_tasks" {
  type    = number
  default = 8
}

variable "target_requests_per_task_per_minute" {
  type    = number
  default = 6000
}

variable "latency_slo_seconds" {
  type    = number
  default = 0.25
}

variable "drift_window" {
  type    = number
  default = 1000
}

variable "drift_psi_threshold" {
  type    = number
  default = 0.25
}

variable "log_retention_days" {
  type    = number
  default = 30
}

variable "alert_email" {
  type    = string
  default = ""
}
