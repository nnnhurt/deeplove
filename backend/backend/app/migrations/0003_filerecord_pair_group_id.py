# Generated manually for pair uploads

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("app", "0002_filerecord_user"),
    ]

    operations = [
        migrations.AddField(
            model_name="filerecord",
            name="pair_group_id",
            field=models.UUIDField(
                blank=True,
                null=True,
                verbose_name="Идентификатор пары (два файла для WSN)",
            ),
        ),
    ]
