
def prepare_categories(data):
    return data.fillna('Unknown').astype(str)


def prepare_text(data):
    return data.fillna('').astype(str)


def split_pipe(text):
    return [
        value.strip()
        for value in text.split('|')
        if value.strip()
    ]



def split_comma(text):
    return [
        value.strip()
        for value in text.split(',')
        if value.strip()
    ]

