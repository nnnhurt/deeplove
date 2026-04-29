from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("app", "0003_filerecord_pair_group_id"),
    ]

    operations = [
        migrations.AddField(
            model_name="filerecord",
            name="error_message",
            field=models.TextField(
                blank=True,
                default="",
                verbose_name="Текст ошибки обработки",
            ),
        ),
    ]

