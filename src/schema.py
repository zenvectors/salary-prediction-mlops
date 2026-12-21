from pydantic import BaseModel, ConfigDict, Field, field_validator


class Vacancy(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

    title: str = Field(min_length=1, max_length=500)
    location: str | None = Field(default=None, max_length=2000)
    company_name: str | None = Field(default=None, max_length=2000)
    formatted_experience_level: str | None = Field(default=None, max_length=2000)
    formatted_work_type: str | None = Field(default=None, max_length=2000)
    remote_allowed: int = Field(default=0, ge=0, le=1)
    company_size: float | None = Field(default=None, ge=0)
    company_industry: str | None = Field(default=None, max_length=20000)
    speciality: str | None = Field(default=None, max_length=20000)
    employee_count: float | None = Field(default=None, ge=0)
    follower_count: float | None = Field(default=None, ge=0)
    job_industry: str | None = Field(default=None, max_length=20000)
    skill_name: str | None = Field(default=None, max_length=20000)
    benefits: str | None = Field(default=None, max_length=20000)
    benefits_count: float | None = Field(default=None, ge=0)


    @field_validator('title')
    @classmethod
    def check_title(cls, value):
        if not value.strip():
            raise ValueError('Title must not be empty')
        return value
