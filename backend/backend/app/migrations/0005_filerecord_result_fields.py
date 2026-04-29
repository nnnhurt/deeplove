from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("app", "0004_filerecord_error_message"),
    ]

    operations = [
        migrations.AddField(
            model_name="filerecord",
            name="result_pred",
            field=models.CharField(
                blank=True,
                default="",
                max_length=64,
                verbose_name="Результат классификации (label)",
            ),
        ),
        migrations.AddField(
            model_name="filerecord",
            name="result_proba",
            field=models.JSONField(
                blank=True,
                null=True,
                verbose_name="Вероятности классов",
            ),
        ),
    ]

