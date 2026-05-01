from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("app", "0005_filerecord_result_fields"),
    ]

    # В некоторых окружениях эти колонки могли появиться вручную/раньше,
    # поэтому делаем миграцию идемпотентной на уровне БД.
    operations = [
        migrations.SeparateDatabaseAndState(
            database_operations=[
                migrations.RunSQL(
                    sql='ALTER TABLE "app_filerecord" ADD COLUMN IF NOT EXISTS "s3_raw_url" text NOT NULL DEFAULT \'\'',
                    reverse_sql=migrations.RunSQL.noop,
                ),
                migrations.RunSQL(
                    sql='ALTER TABLE "app_filerecord" ADD COLUMN IF NOT EXISTS "s3_normalized_url" text NOT NULL DEFAULT \'\'',
                    reverse_sql=migrations.RunSQL.noop,
                ),
                migrations.RunSQL(
                    sql='ALTER TABLE "app_filerecord" ADD COLUMN IF NOT EXISTS "result_timeline" jsonb NULL',
                    reverse_sql=migrations.RunSQL.noop,
                ),
            ],
            state_operations=[
                migrations.AddField(
                    model_name="filerecord",
                    name="s3_raw_url",
                    field=models.TextField(
                        blank=True,
                        default="",
                        verbose_name="S3 URL сырого CSV (raw.csv) от konvertor",
                    ),
                ),
                migrations.AddField(
                    model_name="filerecord",
                    name="s3_normalized_url",
                    field=models.TextField(
                        blank=True,
                        default="",
                        verbose_name="S3 URL нормализованных данных (normalized.json) от konvertor",
                    ),
                ),
                migrations.AddField(
                    model_name="filerecord",
                    name="result_timeline",
                    field=models.JSONField(
                        blank=True,
                        null=True,
                        verbose_name="Timeline вероятностей (sliding window)",
                    ),
                ),
            ],
        )
    ]

